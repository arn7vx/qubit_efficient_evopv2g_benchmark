"""Unified optimisation runner for the revision experiments.

Methods
  PCE   : PCE circuit (pce_sim) + relaxed objective, DE or SPSA controller
  CR    : direct classical relaxation (z in [-b, b]), DE or SPSA controller
  RCP   : random circuit parameters (no optimisation), same circuit and decoder
  RS    : uniform random route/action strings

Every evaluation is decoded twice and validated exactly:
  std    : row-wise argmax (ties -> highest choice index, as numpy's reversed
           stable argsort used in the archived runs), action bits at 0.5
  masked : sequential argmax over structurally allowed choices (unused
           customers, stations while the S+1 allowance remains, PAD)
Both decoders only feed the archives; the optimiser sees the relaxed loss only.
"""
import math, time, os
os.environ.setdefault("OMP_NUM_THREADS", "1")   # one thread per worker process
from collections import Counter
import numpy as np
from scipy.optimize import differential_evolution
from evop_reimpl import simulate, relaxed_objective

# Penalty shapes (w_rep, w_bat, w_sta), each with total weight 3
SHAPES = {"balanced": (1, 1, 1), "repeat_heavy": (1.5, .75, .75),
          "battery_heavy": (.75, 1.5, .75), "station_heavy": (.75, .75, 1.5)}


class Budget(Exception):
    """Raised inside the objective once the evaluation budget is used, to stop the controller."""
    pass


def decode_std(inst, p, x):
    """Independent decoder: largest probability per route position, action bits at 0.5."""
    choice = [int(np.argsort(row)[::-1][0]) for row in p]
    # choice column j < N -> physical node j + 1; column N -> PAD
    slots = tuple(c + 1 if c < inst.N else inst.PAD for c in choice)
    bits = x[inst.m_route:].reshape(inst.R, 2)
    acts = tuple(int(b0 >= 0.5) + 2 * int(b1 >= 0.5) for b0, b1 in bits)
    return slots, acts


def decode_masked(inst, p, x):
    """Constraint-aware decoder: positions in order, most probable choice that is still allowed."""
    used = set(); nst = 0; slots = []
    for row in p:
        # candidate choices from most to least probable
        order = np.argsort(row)[::-1]
        for c in order:
            c = int(c)
            if c < inst.C:
                # customer: allowed only if not used yet
                if c in used: continue
                used.add(c); slots.append(c + 1); break
            elif c < inst.N:
                # station: allowed while fewer than S + 1 station events are used
                if nst >= inst.limit: continue
                nst += 1; slots.append(c + 1); break
            else:
                # PAD is always allowed
                slots.append(inst.PAD); break
    bits = x[inst.m_route:].reshape(inst.R, 2)
    acts = tuple(int(b0 >= 0.5) + 2 * int(b1 >= 0.5) for b0, b1 in bits)
    return tuple(slots), acts


def soft_from_z(inst, z, alpha):
    """Correlators -> route-choice probabilities p and sharpened values x (same transform as the loss)."""
    s = np.tanh(alpha * z); x = 0.5 * (1 + s)
    raw = x[:inst.m_route].reshape(inst.R, inst.N + 1)
    pos = np.clip(raw, 0, 1) + 1e-12
    return pos / pos.sum(axis=1, keepdims=True), x


def physical_key(inst, slots, acts):
    """Canonical route identity (PAD removed, actions kept only at stations), used to count distinct routes."""
    return tuple((v, a if inst.C < v <= inst.N else 0) for v, a in zip(slots, acts) if v != inst.PAD)


class Tracker:
    """Evaluation counter, exact validation and anytime archive for one run.

    For both decoders it keeps the best feasible profit, the number of feasible
    decodes, the first-feasible and best-attainment evaluations, snapshots at the
    k=2, k=3 and k=4 budget caps, and a 50-point anytime curve. It also records
    failure reasons, distinct routes and raw-versus-sharpened decode disagreement.
    """

    def __init__(self, inst, B, caps, alpha=None, cfg=None, zfun=None, grid=50):
        self.inst, self.B, self.cfg, self.zfun, self.alpha = inst, B, cfg, zfun, alpha
        # caps: budgets at which the archive is snapshotted; grid: anytime-curve checkpoints
        self.caps = sorted(set(caps)); self.grid = [max(1, int(round(B * f / grid))) for f in range(1, grid + 1)]
        self.n = 0
        self.best = {"std": None, "masked": None}; self.best_rec = {"std": None, "masked": None}
        self.feas = {"std": 0, "masked": 0}; self.first = {"std": None, "masked": None}
        self.attain = {"std": None, "masked": None}
        self.fail = Counter(); self.routes = Counter(); self.raw_disagree = 0
        self.snap = {"std": {}, "masked": {}}; self.curve = {"std": [], "masked": []}
        self.best_theta = None   # parameters and correlators behind the best std route

    def _record(self, key, slots, acts, theta=None, z=None):
        """Validate one decoded candidate and update the archive of decoder `key`."""
        prof, why = simulate(self.inst, slots, acts)
        if prof is None:
            if key == "std": self.fail[why] += 1
            return
        self.feas[key] += 1
        if self.first[key] is None: self.first[key] = self.n
        if self.best[key] is None or prof > self.best[key] + 1e-9:
            self.best[key] = prof; self.attain[key] = self.n
            self.best_rec[key] = (slots, acts)
            if key == "std" and theta is not None: self.best_theta = (np.array(theta, copy=True), np.array(z, copy=True))

    def candidate(self, p, x, theta=None, z=None, raw_check=None):
        """Count one evaluation from soft values p, x: decode with both decoders and validate."""
        self.n += 1
        s1, a1 = decode_std(self.inst, p, x)
        self.routes[physical_key(self.inst, s1, a1)] += 1
        self._record("std", s1, a1, theta, z)
        s2, a2 = decode_masked(self.inst, p, x)
        self._record("masked", s2, a2)
        if raw_check is not None:
            # would decoding the raw correlators (without sharpening) give a different route?
            zr = raw_check[:self.inst.m_route].reshape(self.inst.R, self.inst.N + 1)
            sr = tuple(int(np.argsort(r)[::-1][0]) for r in zr)
            sr = tuple(c + 1 if c < self.inst.N else self.inst.PAD for c in sr)
            if sr != s1: self.raw_disagree += 1
        for key in ("std", "masked"):
            if self.n in self.caps: self.snap[key][self.n] = self.best[key]
        if self.n in self.grid:
            for key in ("std", "masked"): self.curve[key].append(self.best[key])

    def raw_candidate(self, slots, acts):
        """Count one evaluation from an explicit route (random search)."""
        self.n += 1
        self.routes[physical_key(self.inst, slots, acts)] += 1
        self._record("std", slots, acts)
        # masked decoding of a uniform random string: resample structurally invalid choices
        self._record("masked", *self._mask_random(slots, acts))
        for key in ("std", "masked"):
            if self.n in self.caps: self.snap[key][self.n] = self.best[key]
        if self.n in self.grid:
            for key in ("std", "masked"): self.curve[key].append(self.best[key])

    def _mask_random(self, slots, acts):
        """Constraint-aware variant of random search: replace each disallowed choice by a random allowed one."""
        inst = self.inst; used = set(); nst = 0; out = []
        rng = self._rng
        for v in slots:
            allowed = [c for c in range(1, inst.N + 1) if (c <= inst.C and c not in used) or (c > inst.C and nst < inst.limit)] + [inst.PAD]
            if v not in allowed: v = allowed[rng.integers(len(allowed))]
            if v != inst.PAD and v <= inst.C: used.add(v)
            elif v != inst.PAD: nst += 1
            out.append(v)
        return tuple(out), acts

    def objective(self, vec):
        """Loss seen by the controller: parameters -> correlators -> relaxed loss.

        Each call is one evaluation: the candidate is also decoded and validated.
        """
        if self.n >= self.B: raise Budget
        z = self.zfun(vec)
        a, b, g, w = self.cfg
        val, p, x = relaxed_objective(self.inst, z, a, b, g, w)
        self.candidate(p, x, theta=vec, z=z, raw_check=z)
        return val

    def summary(self, pstar):
        """One output row: ratios to the exact optimum pstar, reliability, anytime and diagnostic fields."""
        out = dict(evals=self.n)
        for key in ("std", "masked"):
            b = self.best[key]
            out[f"{key}_feasible_found"] = b is not None
            out[f"{key}_ratio"] = b / pstar if b is not None else np.nan
            out[f"{key}_fdf"] = self.feas[key] / max(1, self.n)          # feasible-decode fraction
            out[f"{key}_first_feasible"] = self.first[key]
            out[f"{key}_attain_best"] = self.attain[key]
            for cap in self.caps:
                # a run that stopped early (DE convergence) carries its final best forward
                v = self.snap[key].get(cap, self.best[key] if self.n < cap else None)
                out[f"{key}_ratio_at_{cap}"] = v / pstar if v is not None else np.nan
            out[f"{key}_curve"] = ";".join("" if v is None else f"{v / pstar:.5f}" for v in self.curve[key])
        # route diversity
        out["unique_routes"] = len(self.routes)
        tot = sum(self.routes.values())
        pr = np.array(list(self.routes.values())) / max(1, tot)
        out["route_entropy_bits"] = float(-(pr * np.log2(pr)).sum()) if tot else 0.0
        out["raw_decode_disagree_frac"] = self.raw_disagree / max(1, self.n)
        # share of evaluations failing each check (independent decoder)
        for k in ("repeated customer", "station visit limit", "battery infeasible"):
            out["fail_" + k.split()[0]] = self.fail[k] / max(1, self.n)
        # best route with station actions, as "node:action" pairs
        rec = self.best_rec["std"]
        out["best_route"] = "" if rec is None else " ".join(f"{v}:{a}" for v, a in zip(*rec))
        return out


def run_controller(tracker, ctrl, x0, bounds, seed, spsa_c=0.2, spsa_target=0.2 * math.pi):
    """Run DE or SPSA on tracker.objective until the budget is reached; return how it ended."""
    if ctrl == "DE":
        dim = len(x0)
        # enough generations to exhaust the budget (population = popsize * dim = 2 * dim)
        gens = max(1, math.ceil(tracker.B / (2 * dim)) + 1)
        try:
            r = differential_evolution(tracker.objective, bounds, strategy="best1bin", maxiter=gens, popsize=2,
                                       tol=0.01, mutation=(0.5, 1.0), recombination=0.7, seed=seed, polish=False,
                                       init="latinhypercube", x0=x0, updating="immediate", workers=1)
            # DE can stop early when its tolerance is met
            return "converged" if tracker.n < tracker.B else "budget"
        except Budget:
            return "budget"
    else:
        from qiskit_algorithms.optimizers import SPSA
        from qiskit_algorithms.utils import algorithm_globals
        algorithm_globals.random_seed = seed
        try:
            # automatic gain calibration (its evaluations count towards the budget)
            lr, pert = SPSA.calibrate(tracker.objective, x0, c=spsa_c, target_magnitude=spsa_target)
            SPSA(maxiter=tracker.B, blocking=False, trust_region=False, learning_rate=lr, perturbation=pert,
                 resamplings=1, second_order=False).minimize(tracker.objective, x0=x0)
            return "completed"
        except Budget:
            return "budget"


def finite_shot_check(inst, circ, theta, alpha, ref, pstar, rng, shots_list=(1000, 10000, 100000), reps=5):
    """Re-estimate the correlators of the best parameters from finite shots and decode again.

    Reports, per shot count, how often the same route is recovered, how often the
    noisy decode is feasible, and its mean optimum ratio when feasible.
    """
    out = {}
    for S in shots_list:
        same = feas = 0; ratios = []
        for _ in range(reps):
            z = circ.expectations(theta, shots=S, rng=rng)
            p, x = soft_from_z(inst, z, alpha)
            s, a = decode_std(inst, p, x)
            if (s, a) == ref: same += 1
            prof, _ = simulate(inst, s, a)
            if prof is not None: feas += 1; ratios.append(prof / pstar)
        out[f"shots{S}_same"] = same / reps; out[f"shots{S}_feasible"] = feas / reps
        out[f"shots{S}_ratio_mean"] = float(np.mean(ratios)) if ratios else np.nan
    return out


def margins_at(inst, z, alpha):
    """Decision margins of a correlator vector: how close the decoded route is to a decision boundary."""
    # gap between the two largest raw correlators in each route row
    zr = z[:inst.m_route].reshape(inst.R, inst.N + 1)
    srt = np.sort(zr, axis=1)
    raw_gap = srt[:, -1] - srt[:, -2]
    # the same gap after sharpening, and rows where sharpening produced an exact tie
    p, x = soft_from_z(inst, z, alpha)
    ps = np.sort(p, axis=1)
    prob_gap = ps[:, -1] - ps[:, -2]
    ties = int(np.sum(ps[:, -1] == ps[:, -2]))
    # action bits: distance of the raw correlator from the threshold at 0
    bits = z[inst.m_route:]
    return dict(raw_min_gap=float(raw_gap.min()), raw_median_gap=float(np.median(raw_gap)),
                prob_min_gap=float(prob_gap.min()), sharpened_tied_rows=ties,
                bit_min_margin=float(np.abs(bits).min()))
