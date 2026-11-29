"""Classical control experiments at the matched k=4 evaluation budget.

RS     : uniform random sampling in the same encoded route/action space.
CR-DE  : DE applied directly to the m relaxed variables (no PCE layer),
         using the frozen k=4 DE configuration.
CR-SPSA: SPSA applied directly to the m relaxed variables, using the frozen
         k=4 SPSA configuration.
Anytime snapshots are stored at the k=2, k=3 and k=4 budget caps.

All methods use the independent decoder and the exact simulator, on the 89
held-out instances with seeds 6-15. Output: data/controls.csv.
"""
import sys, os, json, math, time
os.environ["OMP_NUM_THREADS"] = "1"   # one thread per worker process
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import differential_evolution
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evop_reimpl import load_bank, simulate, relaxed_objective, decode
from load import load, S

# Penalty shapes (w_rep, w_bat, w_sta)
SHAPES = {"balanced": (1, 1, 1), "repeat_heavy": (1.5, .75, .75),
          "battery_heavy": (.75, 1.5, .75), "station_heavy": (.75, .75, 1.5)}
INSTS = load_bank(S + "/data/final_instances.json")


class Budget(Exception):
    """Raised once the evaluation budget is used, to stop the optimiser."""
    pass


class Tracker:
    """Counts evaluations, validates each decoded route and keeps the best feasible profit."""

    def __init__(self, inst, caps, cfg=None):
        self.inst, self.caps, self.cfg = inst, sorted(caps), cfg
        self.B = self.caps[-1]   # the largest cap (k=4 budget) is the run budget
        self.n = 0; self.nfeas = 0; self.best = None; self.first = None
        self.fail = {"repeated customer": 0, "station visit limit": 0, "battery infeasible": 0}
        self.snap = {}

    def record(self, slots, acts):
        """Validate one candidate route and update the archive."""
        self.n += 1
        prof, why = simulate(self.inst, slots, acts)
        if prof is None:
            self.fail[why] += 1
        else:
            self.nfeas += 1
            if self.first is None: self.first = self.n
            if self.best is None or prof > self.best + 1e-12: self.best = prof
        if self.n in self.caps: self.snap[self.n] = self.best

    def f(self, z):
        """Objective for the classical relaxation: z (correlator values) -> relaxed loss."""
        if self.n >= self.B: raise Budget
        z = np.clip(z, -1.0, 1.0)   # valid expectation-value range
        a, b, g, w = self.cfg
        val, p, x = relaxed_objective(self.inst, z, a, b, g, w)
        self.record(*decode(self.inst, p, x))
        return val


def run_rs(inst, seed, caps):
    """Random search: uniform choice per route position and uniform action codes."""
    rng = np.random.default_rng(seed)
    t = Tracker(inst, caps)
    choices = np.array(list(range(1, inst.N + 1)) + [inst.PAD])
    for _ in range(t.B):
        t.record(tuple(rng.choice(choices, inst.R)), tuple(rng.integers(0, 4, inst.R)))
    return t


def run_de(inst, seed, caps, cfg):
    """DE on the m relaxed variables in [-1, 1], same DE settings as the PCE runs."""
    t = Tracker(inst, caps, cfg)
    m = inst.m
    x0 = np.random.default_rng(seed).uniform(-1, 1, m)
    gens = max(1, math.ceil(t.B / (2 * m)) + 1)   # enough generations to reach the budget
    try:
        differential_evolution(t.f, [(-1, 1)] * m, strategy="best1bin", maxiter=gens, popsize=2,
                               tol=0.01, mutation=(0.5, 1.0), recombination=0.7, seed=seed,
                               polish=False, init="latinhypercube", x0=x0, updating="immediate", workers=1)
    except Budget:
        pass
    return t


def run_spsa(inst, seed, caps, cfg):
    # SPSA with Spall gains and the same automatic calibration rule as the PCE runs;
    # perturbation and target step are rescaled from the 2*pi angle range to the [-1,1] range.
    t = Tracker(inst, caps, cfg)
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, inst.m)
    scale = 2.0 / (2 * math.pi)
    c, target = 0.2 * scale, 0.2 * math.pi * scale
    try:
        # calibration: average gradient magnitude over 25 random directions sets the step size a
        mags = 0.0
        for _ in range(25):
            d = rng.choice([-1.0, 1.0], inst.m)
            mags += abs((t.f(x + c * d) - t.f(x - c * d)) / (2 * c))
        mags /= 25
        a = target / mags if mags > 0 else target
        if a < 1e-10: a = target
        # SPSA iterations with standard decaying gains a_k and c_k
        k = 1
        while True:
            ak, ck = a / k ** 0.602, c / k ** 0.101
            d = rng.choice([-1.0, 1.0], inst.m)
            g = (t.f(x + ck * d) - t.f(x - ck * d)) / (2 * ck) * d
            x = np.clip(x - ak * g, -1, 1)
            k += 1
    except Budget:
        pass
    return t


def job(args):
    """Run one control run and return its output row."""
    method, key, seed, caps, cfg, pstar = args
    inst = INSTS[key]
    t0 = time.time()
    if method == "RS": t = run_rs(inst, seed, caps)
    elif method == "CR-DE": t = run_de(inst, seed, caps, cfg)
    else: t = run_spsa(inst, seed, caps, cfg)
    # carry forward snapshot if a run ended before a cap (DE early stop)
    out = dict(method=method, instance_key=key, N=inst.N, profile=inst.profile, seed=seed,
               evals=t.n, feasible_found=t.best is not None,
               best_profit=t.best, optimum_ratio=(t.best / pstar if t.best is not None else np.nan),
               feasible_decode_fraction=t.nfeas / max(1, t.n), first_feasible=t.first,
               rep_frac=t.fail["repeated customer"] / max(1, t.n),
               sta_frac=t.fail["station visit limit"] / max(1, t.n),
               bat_frac=t.fail["battery infeasible"] / max(1, t.n), runtime=time.time() - t0)
    last = None
    # best ratio reached at the k=2, k=3 and k=4 budgets
    for j, cap in enumerate(sorted(caps)):
        v = t.snap.get(cap, None if t.n >= cap else t.best)
        out[f"ratio_k{j+2}budget"] = v / pstar if v is not None else np.nan
    return out


if __name__ == "__main__":
    cal, tr, base, sel = load()
    caps_by_N = tr.groupby(["N", "compression_order"]).evaluation_budget.first().unstack()
    held = tr[["instance_key", "N"]].drop_duplicates()
    # one RS, one CR-DE and one CR-SPSA run per held-out instance and seed
    jobs = []
    for _, r in held.iterrows():
        caps = [int(caps_by_N.loc[r.N, k]) for k in (2, 3, 4)]
        pstar = base[r.instance_key]["profit"]
        for seed in range(6, 16):
            jobs.append(("RS", r.instance_key, seed, caps, None, pstar))
            for m, c in (("CR-DE", "differential_evolution"), ("CR-SPSA", "spsa")):
                # inherit the frozen k=4 PCE configuration of the same controller
                s = sel[f"N{r.N}_k4_{c}"]
                cfg = (s["alpha"], s["beta"], s["gamma"], SHAPES[s["penalty_shape"]])
                jobs.append((m, r.instance_key, seed, caps, cfg, pstar))
    jobs.sort(key=lambda j: -INSTS[j[1]].N)   # largest instances first
    print(len(jobs), "jobs", flush=True)
    res = []
    with Pool(9) as pool:
        for i, o in enumerate(pool.imap_unordered(job, jobs, chunksize=2)):
            res.append(o)
            if i % 300 == 0: print(i, time.strftime("%X"), flush=True)
    pd.DataFrame(res).to_csv(S + "/data/controls.csv", index=False)
    print("done")
