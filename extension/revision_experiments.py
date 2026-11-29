"""Revision experiments. Usage: python3 revision_experiments.py <experiment>

Experiments (all on the frozen benchmark; results go to results/<experiment>.csv)
  reproduce        exact replay of archived main-study runs (check of the re-implementation)
  pce_common       PCE with k=2, 3, 4 and DE/SPSA, every k given the k=4 budget, seeds 6-10
  baselines        random search (seeds 6-15) and random circuit parameters (seeds 6-10)
  cr_inherited     classical relaxation with the frozen k=4 PCE settings
  cr_calibrate     classical relaxation calibration on the development instances (324 configurations)
  cr_transfer      calibrated classical relaxation on the held-out instances (needs select_cr.py first)
  noisy_opt        PCE-SPSA (k=4) optimised with finite shots and global depolarising noise, N=8 and 11
  cr_spsa_box      sensitivity: calibrated CR-SPSA with correlators restricted to [-b, b]
  config_controls  default and two random configurations (k=4), plus fresh-seed reruns on the development instances

Every run is described by a job dictionary ("spec") and executed by job() in a worker process.
"""
import sys, os, math, time, json
os.environ["OMP_NUM_THREADS"] = "1"   # one thread per worker process
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from load import load, S
from evop_reimpl import load_bank
from pce_sim import PCECircuit
from runner import Tracker, run_controller, finite_shot_check, margins_at, SHAPES

INSTS = load_bank(S + "/data/final_instances.json")
OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
_CIRC = {}   # cache of circuits, one per (m, k)


def circ(m, k):
    """Return the PCE circuit for m variables at order k (built once per process)."""
    if (m, k) not in _CIRC: _CIRC[(m, k)] = PCECircuit(m, k)
    return _CIRC[(m, k)]


def job(spec):
    """Run one optimisation run described by `spec` and return its output row.

    Common keys: method (PCE, CR, RCP, RS), instance_key, seed, B (evaluation budget),
    caps (budgets at which the archive is snapshotted), pstar (exact optimum) and,
    where used, alpha, beta, gamma, shape (the relaxed-loss configuration).
    """
    t0 = time.time()
    inst = INSTS[spec["instance_key"]]; pstar = spec["pstar"]; seed = spec["seed"]; B = spec["B"]
    a, b, g, shape = spec.get("alpha"), spec.get("beta"), spec.get("gamma"), spec.get("shape")
    cfg = (a, b, g, SHAPES[shape]) if shape else None
    method = spec["method"]; out = {k: v for k, v in spec.items() if k not in ("pstar",)}
    if method == "PCE":
        # optimise circuit angles; the circuit supplies the correlators
        C = circ(inst.m, spec["k"])
        zf = C.expectations
        if spec.get("opt_shots") or spec.get("fidelity", 1.0) < 1.0:
            # noisy optimisation: every evaluation uses sampled (and optionally depolarised) correlators
            nrng = np.random.default_rng(5000 + seed)
            S_, F_ = spec.get("opt_shots"), spec.get("fidelity", 1.0)
            zf = lambda th: C.expectations(th, shots=S_, rng=nrng, fidelity=F_)
        tr = Tracker(inst, B, spec["caps"], alpha=a, cfg=cfg, zfun=zf)
        x0 = np.random.default_rng(seed).uniform(0.0, 2.0 * math.pi, C.p)   # fresh initial angles
        out["termination"] = run_controller(tr, spec["ctrl"], x0, [(0.0, 2.0 * math.pi)] * C.p, seed)
        out.update(tr.summary(pstar))
        if tr.best_theta is not None:
            # decision margins of the best route, and optional finite-shot readout check
            th, z = tr.best_theta
            out.update(margins_at(inst, z, a))
            if spec.get("shots"):
                out.update(finite_shot_check(inst, C, th, a, tr.best_rec["std"], pstar, np.random.default_rng(1000 + seed)))
    elif method == "CR":
        # classical relaxation: optimise the m correlator values directly, no circuit
        bb = spec["init_scale"]                         # initial range [-b, b]
        lim = bb if spec.get("box_domain") else 1.0     # evaluation clip range
        tr = Tracker(inst, B, spec["caps"], alpha=a, cfg=cfg, zfun=lambda v: np.clip(v, -lim, lim))
        x0 = np.random.default_rng(seed).uniform(-bb, bb, inst.m)
        # SPSA step sizes are rescaled from the 2*pi angle range to the [-b, b] range
        sc = bb / math.pi
        out["termination"] = run_controller(tr, spec["ctrl"], x0, [(-bb, bb)] * inst.m, seed,
                                            spsa_c=0.2 * sc, spsa_target=0.2 * math.pi * sc)
        out.update(tr.summary(pstar))
    elif method == "RCP":
        # random circuit parameters: a fresh random angle vector for every evaluation, no optimisation
        C = circ(inst.m, spec["k"]); rng = np.random.default_rng(seed)
        from runner import soft_from_z
        tr = Tracker(inst, B, spec["caps"])
        for _ in range(B):
            z = C.expectations(rng.uniform(0, 2 * math.pi, C.p))
            p, x = soft_from_z(inst, z, a)
            tr.candidate(p, x, raw_check=z)
        out.update(tr.summary(pstar))
    elif method == "RS":
        # random search: uniform route choices and actions in the same encoded space
        rng = np.random.default_rng(seed)
        tr = Tracker(inst, B, spec["caps"]); tr._rng = np.random.default_rng(10_000 + seed)
        choices = np.array(list(range(1, inst.N + 1)) + [inst.PAD])
        for _ in range(B):
            tr.raw_candidate(tuple(int(v) for v in rng.choice(choices, inst.R)), tuple(int(v) for v in rng.integers(0, 4, inst.R)))
        out.update(tr.summary(pstar))
    out["runtime_s"] = time.time() - t0
    out.pop("caps", None)
    return out


def run_jobs(jobs, name, workers=9):
    """Run all jobs in parallel and write results/<name>.csv."""
    print(name, len(jobs), "jobs", time.strftime("%X"), flush=True)
    # longest jobs first, for better load balancing
    jobs = sorted(jobs, key=lambda j: -j["B"] * (3 if j["method"] == "PCE" else 1))
    res = []
    with Pool(workers) as pool:
        for i, o in enumerate(pool.imap_unordered(job, jobs, chunksize=1)):
            res.append(o)
            if i % max(1, len(jobs) // 20) == 0: print(name, i, time.strftime("%X"), flush=True)
    df = pd.DataFrame(res); df.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print(name, "done", time.strftime("%X"), flush=True)
    return df


def setup():
    """Load the main-study archive, the per-(N, k) budgets B = 15p, the held-out instances and the development instances."""
    cal, tr, base, sel = load()
    budgets = tr.groupby(["N", "compression_order"]).evaluation_budget.first().unstack()
    held = tr[["instance_key", "N"]].drop_duplicates().sort_values(["N", "instance_key"])
    # development (calibration) instance for each problem size
    dev = {6: "C05_S01_2", 7: "C05_S02_2", 8: "C05_S03_2", 9: "C06_S03_2", 10: "C07_S03_2", 11: "C07_S04_2"}
    return cal, tr, base, sel, budgets, held, dev


CTRL = {"DE": "differential_evolution", "SPSA": "spsa"}

if __name__ == "__main__":
    exp = sys.argv[1]
    cal, tr, base, sel, budgets, held, dev = setup()
    # archive snapshots are taken at the k=2, k=3 and k=4 budgets of size N
    def caps(N): return [int(budgets.loc[N, k]) for k in (2, 3, 4)]
    # frozen configuration selected in the main study for package (N, k, controller)
    def selcfg(N, k, ctrl):
        s = sel[f"N{N}_k{k}_{CTRL[ctrl]}"]; return dict(alpha=s["alpha"], beta=s["beta"], gamma=s["gamma"], shape=s["penalty_shape"])
    jobs = []
    if exp == "reproduce":
        # replay one archived run per (N, k, controller) at N = 6, 9 and 11, and compare with the archive
        rows = tr[(tr.seed == 6) & (tr.N.isin([6, 9, 11]))].groupby(["N", "compression_order", "ctrl"]).head(1)
        for _, r in rows.iterrows():
            jobs.append(dict(method="PCE", instance_key=r.instance_key, N=int(r.N), k=int(r.compression_order), ctrl=r.ctrl,
                             seed=int(r.seed), B=int(r.evaluation_budget), caps=[int(r.evaluation_budget)],
                             pstar=base[r.instance_key]["profit"], **selcfg(int(r.N), int(r.compression_order), r.ctrl)))
        df = run_jobs(jobs, "reproduce")
        m = df.merge(tr, left_on=["instance_key", "k", "ctrl", "seed"], right_on=["instance_key", "compression_order", "ctrl", "seed"])
        print(m[["instance_key", "k", "ctrl", "std_ratio", "optimum_ratio", "std_fdf", "feasible_decode_fraction"]].to_string())
    elif exp == "pce_common":   # E1: all k at the common k=4 cap, seeds 6-10
        # finite-shot readout check is run for k=4 only
        for _, r in held.iterrows():
            N = int(r.N)
            for k in (2, 3, 4):
                for ctrl in ("DE", "SPSA"):
                    for seed in range(6, 11):
                        jobs.append(dict(method="PCE", instance_key=r.instance_key, N=N, k=k, ctrl=ctrl, seed=seed,
                                         B=int(budgets.loc[N, 4]), caps=caps(N), shots=(k == 4),
                                         pstar=base[r.instance_key]["profit"], **selcfg(N, k, ctrl)))
        run_jobs(jobs, "pce_common")
    elif exp == "baselines":    # RS and RCP with both decoders, seeds 6-15
        # RCP uses the k=4 circuit and the k=4 SPSA sharpening value alpha
        for _, r in held.iterrows():
            N = int(r.N)
            for seed in range(6, 16):
                jobs.append(dict(method="RS", instance_key=r.instance_key, N=N, seed=seed, B=int(budgets.loc[N, 4]),
                                 caps=caps(N), pstar=base[r.instance_key]["profit"]))
                if seed <= 10:
                    jobs.append(dict(method="RCP", instance_key=r.instance_key, N=N, k=4, seed=seed, B=int(budgets.loc[N, 4]),
                                     caps=caps(N), pstar=base[r.instance_key]["profit"], **selcfg(N, 4, "SPSA")))
        run_jobs(jobs, "baselines")
    elif exp == "cr_inherited":
        # classical relaxation reusing the frozen k=4 PCE configuration, initial range b = 1
        for _, r in held.iterrows():
            N = int(r.N)
            for ctrl in ("DE", "SPSA"):
                for seed in range(6, 11):
                    jobs.append(dict(method="CR", instance_key=r.instance_key, N=N, ctrl=ctrl, seed=seed, init_scale=1.0,
                                     B=int(budgets.loc[N, 4]), caps=caps(N), pstar=base[r.instance_key]["profit"], **selcfg(N, 4, ctrl)))
        run_jobs(jobs, "cr_inherited")
    elif exp == "cr_calibrate":
        # full grid on the development instances: 108 PCE settings x 3 initial ranges = 324 configurations, seeds 1-5
        for N, key in dev.items():
            for ctrl in ("DE", "SPSA"):
                for a in (20., 40., 60.):
                    for b in (0., .4, .8):
                        for g in (1., 4., 16.):
                            for shape in SHAPES:
                                for bb in (0.05, 0.25, 1.0):
                                    for seed in range(1, 6):
                                        jobs.append(dict(method="CR", instance_key=key, N=N, ctrl=ctrl, seed=seed, init_scale=bb,
                                                         alpha=a, beta=b, gamma=g, shape=shape, B=int(budgets.loc[N, 4]),
                                                         caps=[int(budgets.loc[N, 4])], pstar=base[key]["profit"]))
        run_jobs(jobs, "cr_calibrate")
    elif exp == "cr_transfer":
        # calibrated classical relaxation (selected by select_cr.py) on the held-out instances
        selc = json.load(open(os.path.join(OUT, "cr_selected.json")))
        for _, r in held.iterrows():
            N = int(r.N)
            for ctrl in ("DE", "SPSA"):
                c = selc[f"{N}_{ctrl}"]
                for seed in range(6, 11):
                    jobs.append(dict(method="CR", instance_key=r.instance_key, N=N, ctrl=ctrl, seed=seed, init_scale=c["init_scale"],
                                     alpha=c["alpha"], beta=c["beta"], gamma=c["gamma"], shape=c["shape"],
                                     B=int(budgets.loc[N, 4]), caps=caps(N), pstar=base[r.instance_key]["profit"]))
        run_jobs(jobs, "cr_transfer")
    elif exp == "noisy_opt":   # finite shots and global depolarising noise during optimisation (k=4, SPSA)
        # conditions: (shots per measurement setting, depolarising fidelity F)
        conds = [(1000, 1.0), (10000, 1.0), (100000, 1.0), (10000, 0.6), (10000, 0.3)]
        for _, r in held[held.N.isin([8, 11])].iterrows():
            N = int(r.N)
            for S_, F_ in conds:
                for seed in (6, 7, 8):
                    jobs.append(dict(method="PCE", instance_key=r.instance_key, N=N, k=4, ctrl="SPSA", seed=seed,
                                     opt_shots=S_, fidelity=F_, B=int(budgets.loc[N, 4]), caps=caps(N),
                                     pstar=base[r.instance_key]["profit"], **selcfg(N, 4, "SPSA")))
        run_jobs(jobs, "noisy_opt")
    elif exp == "cr_spsa_box":   # sensitivity: calibrated CR-SPSA with correlators restricted to [-b, b]
        selc = json.load(open(os.path.join(OUT, "cr_selected.json")))
        for _, r in held.iterrows():
            N = int(r.N); c = selc[f"{N}_SPSA"]
            for seed in range(6, 11):
                jobs.append(dict(method="CR", instance_key=r.instance_key, N=N, ctrl="SPSA", seed=seed, init_scale=c["init_scale"],
                                 box_domain=True, alpha=c["alpha"], beta=c["beta"], gamma=c["gamma"], shape=c["shape"],
                                 B=int(budgets.loc[N, 4]), caps=caps(N), pstar=base[r.instance_key]["profit"]))
        run_jobs(jobs, "cr_spsa_box")
    elif exp == "config_controls":   # default and random configurations for k=4, plus fresh dev seeds
        # two configurations drawn at random from the 108-point grid per (N, controller), with a fixed seed
        rng = np.random.default_rng(20261030)
        grid = [(a, b, g, s) for a in (20., 40., 60.) for b in (0., .4, .8) for g in (1., 4., 16.) for s in SHAPES]
        rand = {(N, ctrl): [grid[i] for i in rng.choice(len(grid), 2, replace=False)] for N in range(6, 12) for ctrl in ("DE", "SPSA")}
        json.dump({f"{N}_{c}": v for (N, c), v in rand.items()}, open(os.path.join(OUT, "random_configs.json"), "w"))
        # prespecified default and the two random configurations on all held-out instances
        for _, r in held.iterrows():
            N = int(r.N)
            for ctrl in ("DE", "SPSA"):
                cfgs = [("default", (40., .4, 4., "balanced"))] + [(f"random{i+1}", c) for i, c in enumerate(rand[(N, ctrl)])]
                for name, (a, b, g, s) in cfgs:
                    for seed in range(6, 11):
                        jobs.append(dict(method="PCE", config=name, instance_key=r.instance_key, N=N, k=4, ctrl=ctrl, seed=seed,
                                         alpha=a, beta=b, gamma=g, shape=s, B=int(budgets.loc[N, 4]), caps=caps(N),
                                         pstar=base[r.instance_key]["profit"]))
        # selected configurations rerun on their development instance with fresh seeds 16-20 (selection optimism)
        for N, key in dev.items():
            for k in (2, 3, 4):
                for ctrl in ("DE", "SPSA"):
                    for seed in range(16, 21):
                        jobs.append(dict(method="PCE", config="selected_fresh_dev", instance_key=key, N=N, k=k, ctrl=ctrl, seed=seed,
                                         B=int(budgets.loc[N, k]), caps=[int(budgets.loc[N, k])], pstar=base[key]["profit"], **selcfg(N, k, ctrl)))
        run_jobs(jobs, "config_controls")
