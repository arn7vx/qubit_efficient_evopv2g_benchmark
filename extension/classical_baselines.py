"""Practical classical baselines on the exact representative EVOP-V2G model.

ILS : greedy insertion construction + first-improvement local search
      (insert, remove, relocate, swap, station insertion, action change)
      + random removal perturbation. Every candidate is one exact-simulator
      evaluation and counts towards the same budget as PCE k=4.
DP  : labelling dynamic programme with battery-profit dominance (0.01 kWh grid),
      used to time the exact reference on the same machine.

Usage: python3 classical_baselines.py <number of worker processes>
Output: results/classical_baselines.csv
"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"   # one thread per worker process
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from evop_reimpl import load_bank, simulate, TARGETS
from load import load, S

INSTS = load_bank(S + "/data/final_instances.json")


class Budget(Exception):
    """Raised once the evaluation budget is used, to stop the search."""
    pass


class ILS:
    """Iterated local search over routes written as lists of (node, action) pairs."""

    def __init__(self, inst, B, seed):
        self.inst, self.B, self.rng = inst, B, np.random.default_rng(seed)
        self.n = 0; self.best = None; self.best_sol = None; self.first = None; self.attain = None

    def ev(self, sol):
        """Evaluate one route with the exact simulator (one budget unit) and update the best found."""
        if self.n >= self.B: raise Budget
        self.n += 1
        inst = self.inst
        if len(sol) > inst.R: return None
        # pad to R positions, as in the encoded representation
        slots = [v for v, _ in sol] + [inst.PAD] * (inst.R - len(sol))
        acts = [a for _, a in sol] + [0] * (inst.R - len(sol))
        p, _ = simulate(inst, slots, acts)
        if p is not None:
            if self.first is None: self.first = self.n
            if self.best is None or p > self.best + 1e-9:
                self.best, self.best_sol, self.attain = p, list(sol), self.n
        return p

    def neighbours(self, sol):
        """Yield all neighbouring routes in random order."""
        inst = self.inst; rng = self.rng; L = len(sol)
        visited = {v for v, _ in sol if v <= inst.C}
        nst = sum(1 for v, _ in sol if v > inst.C)
        moves = []
        # insert an unvisited customer at any position
        for c in range(1, inst.C + 1):
            if c not in visited:
                for i in range(L + 1): moves.append(("ins", c, 0, i))
        # remove a stop
        for i in range(L): moves.append(("rem", i))
        # relocate a stop
        for i in range(L):
            for j in range(L):
                if i != j: moves.append(("rel", i, j))
        # swap two stops
        for i in range(L):
            for j in range(i + 1, L): moves.append(("swp", i, j))
        # insert a station visit with any of the four targets (if the allowance remains)
        if nst < inst.limit:
            for s in range(inst.C + 1, inst.N + 1):
                for a in range(4):
                    for i in range(L + 1): moves.append(("ins", s, a, i))
        # change the target of an existing station visit
        for i, (v, a0) in enumerate(sol):
            if v > inst.C:
                for a in range(4):
                    if a != a0: moves.append(("act", i, a))
        rng.shuffle(moves)
        for mv in moves:
            new = list(sol)
            if mv[0] == "ins": new.insert(mv[3], (mv[1], mv[2]))
            elif mv[0] == "rem": new.pop(mv[1])
            elif mv[0] == "rel": e = new.pop(mv[1]); new.insert(mv[2], e)
            elif mv[0] == "swp": new[mv[1]], new[mv[2]] = new[mv[2]], new[mv[1]]
            else: new[mv[1]] = (new[mv[1]][0], mv[2])
            yield new

    def local_search(self, sol, val):
        """First-improvement local search: accept the first better neighbour and restart."""
        improved = True
        while improved:
            improved = False
            for new in self.neighbours(sol):
                p = self.ev(new)
                if p is not None and p > val + 1e-9:
                    sol, val, improved = new, p, True
                    break
        return sol, val

    def construct(self):
        """Greedy construction: repeatedly insert the customer and position that most increase profit."""
        sol = []; val = self.ev(sol)
        while True:
            best = None
            visited = {v for v, _ in sol}
            for c in range(1, self.inst.C + 1):
                if c in visited: continue
                for i in range(len(sol) + 1):
                    new = sol[:i] + [(c, 0)] + sol[i:]
                    p = self.ev(new)
                    if p is not None and (best is None or p > best[0]): best = (p, new)
            if best is None or best[0] <= val + 1e-9: return sol, val
            val, sol = best

    def run(self):
        """Construct, improve, then perturb and re-improve until the budget is used. Returns runtime."""
        t0 = time.time()
        try:
            sol, val = self.construct()
            sol, val = self.local_search(sol, val)
            while True:
                # perturbation: remove up to two stops, and with probability 0.5 add a random station visit
                new = list(sol)
                for _ in range(min(2, len(new))): new.pop(self.rng.integers(len(new)))
                if self.rng.random() < 0.5 and sum(1 for v, _ in new if v > self.inst.C) < self.inst.limit:
                    new.insert(self.rng.integers(len(new) + 1), (int(self.rng.integers(self.inst.C + 1, self.inst.N + 1)), int(self.rng.integers(4))))
                p = self.ev(new)
                if p is None: p = -1e18
                new, p = self.local_search(new, p)
                # accept if not worse than the current solution
                if p >= val - 1e-9: sol, val = new, p
        except Budget:
            pass
        return time.time() - t0


def dp_solve(inst):
    """Exact optimum by a labelling dynamic programme. Returns (best profit, runtime).

    State: (visited-customer mask, current node, battery in 0.01 kWh units, station events used).
    Labels with the same mask, node and station count are pruned by battery-profit dominance.
    """
    t0 = time.time()
    sc = 100   # 0.01 kWh grid; all instance energies are exact on this grid
    E = np.rint(inst.E * sc).astype(int); res = int(round(inst.Bmin * sc)); B0 = int(round(inst.B0 * sc))
    tg = [int(round(f * inst.Bmax * sc)) for f in TARGETS]
    layer = {(0, 0, B0, 0): 0.0}; best = -1e18; end = inst.N + 1
    for step in range(inst.R + 1):
        nxt = {}
        for (mask, v, b, ns), pr in layer.items():
            # option: drive to END now
            if b - E[v, end] >= res: best = max(best, pr)
            if step == inst.R: continue
            # extend by an unvisited customer
            for c in range(1, inst.C + 1):
                if mask >> (c - 1) & 1: continue
                bb = b - E[v, c]
                if bb < res: continue
                key = (mask | 1 << (c - 1), c, bb, ns); val = pr + inst.reward[c - 1]
                if val > nxt.get(key, -1e18) + 1e-9: nxt[key] = val
            # extend by a station visit with each target, while the allowance remains
            if ns < inst.limit:
                for s in range(inst.C + 1, inst.N + 1):
                    bb = b - E[v, s]
                    if bb < res: continue
                    k = s - inst.C - 1
                    for t in tg:
                        val = pr + max(0, bb - t) / sc * inst.dis[k] - max(0, t - bb) / sc * inst.chg[k]
                        key = (mask, s, t, ns + 1)
                        if val > nxt.get(key, -1e18) + 1e-9: nxt[key] = val
        if not nxt: break
        # dominance pruning: keep a label only if no label with more battery has at least its profit
        groups = {}
        for (mask, v, b, ns), pr in nxt.items(): groups.setdefault((mask, v, ns), []).append((b, pr))
        layer = {}
        for (mask, v, ns), labs in groups.items():
            labs.sort(key=lambda t: (t[0], t[1]), reverse=True); bp = -1e18
            for b, pr in labs:
                if pr > bp + 1e-9: layer[(mask, v, b, ns)] = pr; bp = pr
    return best, time.time() - t0


def job(spec):
    """Run one ILS run or one DP solve and return its output row."""
    inst = INSTS[spec["instance_key"]]
    if spec["method"] == "ILS":
        r = ILS(inst, spec["B"], spec["seed"]); rt = r.run()
        return dict(spec, evals=r.n, feasible_found=r.best is not None, ratio=(r.best or np.nan) / spec["pstar"],
                    first_feasible=r.first, attain_best=r.attain, runtime_s=rt,
                    best_route=" ".join(f"{v}:{a}" for v, a in (r.best_sol or [])))
    best, rt = dp_solve(inst)
    return dict(spec, ratio=best / spec["pstar"], runtime_s=rt)


if __name__ == "__main__":
    cal, tr, base, sel = load()
    budgets = tr.groupby(["N", "compression_order"]).evaluation_budget.first().unstack()
    keys = sorted(base)
    # DP on all 95 instances (timing and a check against the archived optima)
    jobs = [dict(method="DP", instance_key=k, N=INSTS[k].N, pstar=base[k]["profit"]) for k in keys]
    # ILS on the held-out instances, seeds 6-15, with the PCE k=4 budget
    held = tr[["instance_key", "N"]].drop_duplicates()
    for _, r in held.iterrows():
        for seed in range(6, 16):
            jobs.append(dict(method="ILS", instance_key=r.instance_key, N=int(r.N), seed=seed,
                             B=int(budgets.loc[r.N, 4]), pstar=base[r.instance_key]["profit"]))
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with Pool(workers) as pool:
        res = pool.map(job, jobs, chunksize=4)
    df = pd.DataFrame(res); os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    df.to_csv(os.path.join(HERE, "results", "classical_baselines.csv"), index=False)
    # quick summary
    d = df[df.method == "DP"]; print("DP max |ratio-1|", (d.ratio - 1).abs().max(), "median s", d.runtime_s.median())
    i = df[df.method == "ILS"]; print(i.groupby("N").agg(rho=("ratio", "median"), feas=("feasible_found", "mean"), hit=("ratio", lambda s: (s > 1 - 1e-7).mean()), rt=("runtime_s", "median")))
