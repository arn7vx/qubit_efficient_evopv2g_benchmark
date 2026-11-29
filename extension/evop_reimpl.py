"""Independent re-implementation of the representative EVOP-V2G model, exact
validator, relaxed objective and decoder, written from the paper's equations.

Contents
  Inst              : one benchmark instance (nodes, energy matrix, rewards, prices)
  load_bank         : read every instance from final_instances.json
  simulate          : exact simulator; checks a decoded route and returns its profit
  relaxed_objective : differentiable surrogate loss optimised by the controllers
  decode            : independent (row-wise argmax) decoder

Used by the classical control experiments (random search and direct classical
optimisation of the relaxed variables) and by the PCE re-executions.
"""
import json, math
import numpy as np

# Station target battery fractions, selected by two action bits (codes 0..3)
TARGETS = np.array([0.25, 0.50, 0.75, 1.00])


class Inst:
    """One EVOP-V2G instance with precomputed energy matrix and encoding sizes."""

    def __init__(self, key, raw, model):
        self.key = key
        self.profile = raw["meta"]["profile"]
        cs, ss = raw["customers"], raw["stations"]
        self.C, self.S = len(cs), len(ss)
        self.N = self.C + self.S            # problem size
        self.R = self.N + 1                 # route positions, R = C + (S + 1)
        self.limit = self.S + 1             # maximum number of station events
        self.Bmax = float(model["battery_capacity_kwh"])
        self.Bmin = float(model["minimum_reserve_kwh"])
        self.B0 = float(raw["initial_battery_kwh"])
        # physical node indices: 0 START, 1..C customers, C+1..N stations, N+1 END
        xy = [raw["start"]] + [c["xy"] for c in cs] + [s["xy"] for s in ss] + [raw["end"]]
        xy = np.array(xy, float)
        # Manhattan travel energy, E_ij = (km per unit * kWh per km) * (|dx| + |dy|)
        k = float(model["km_per_coordinate_unit"]) * float(model["energy_kwh_per_km"])
        self.E = k * (np.abs(xy[:, None, 0] - xy[None, :, 0]) + np.abs(xy[:, None, 1] - xy[None, :, 1]))
        self.reward = np.array([c["reward"] for c in cs], float)
        self.chg = np.array([s["charge_price"] for s in ss], float)     # buying price per kWh
        self.dis = np.array([s["discharge_price"] for s in ss], float)  # selling price per kWh
        self.PAD = self.N + 2  # route-choice code for PAD (choice column N)
        # logical variables: R x (N+1) route block followed by 2 action bits per position
        self.m_route = self.R * (self.N + 1)
        self.m = self.m_route + 2 * self.R
        # profit bound P_max used to normalise the relaxed profit to [0, 1]
        self.ceiling = float(np.sum(np.maximum(0, self.reward)) + self.limit * 0.75 * self.Bmax * np.max(self.dis))
        self.cust = np.arange(1, self.C + 1)
        self.stat = np.arange(self.C + 1, self.N + 1)
        # E restricted: sources START+real (0..N), targets real (1..N)
        self.E_src_real = self.E[0:self.N + 1, 1:self.N + 1]
        self.E_src_end = self.E[0:self.N + 1, self.N + 1]


def load_bank(path):
    """Return {instance_key: Inst} for every instance in the benchmark file."""
    bank = json.load(open(path))
    return {k: Inst(k, v, bank["model"]) for k, v in bank["instances"].items()}


def simulate(inst, slots, actions):
    """Exact simulator.

    slots: physical node ids (1..N) or PAD; actions: codes 0..3. Returns (profit or None, reason).
    Checks run in a fixed order (repeated customer, station limit, battery), so the
    reason is the first violation detected.
    """
    # structural rule 1: each customer at most once
    custs = [v for v in slots if 1 <= v <= inst.C]
    if len(custs) != len(set(custs)):
        return None, "repeated customer"
    # structural rule 2: at most S + 1 station events
    nst = sum(1 for v in slots if inst.C < v <= inst.N)
    if nst > inst.limit:
        return None, "station visit limit"
    # exact battery propagation along the route (PAD entries are skipped)
    b = inst.B0
    profit = 0.0
    src = 0
    for v, a in zip(slots, actions):
        if v == inst.PAD:
            continue
        b -= inst.E[src, v]
        if b < inst.Bmin - 1e-9:
            return None, "battery infeasible"
        if v <= inst.C:
            # customer: collect its reward
            profit += inst.reward[v - 1]
        else:
            # station: sell energy above the target (V2G) or buy energy up to it
            s = v - inst.C - 1
            tgt = TARGETS[a] * inst.Bmax
            profit += max(0.0, b - tgt) * inst.dis[s] - max(0.0, tgt - b) * inst.chg[s]
            b = tgt
        src = v
    # final leg to END must also respect the reserve
    b -= inst.E[src, inst.N + 1]
    if b < inst.Bmin - 1e-9:
        return None, "battery infeasible"
    return profit, ""


def relaxed_objective(inst, z, alpha, beta, gamma, w):
    """Relaxed loss of the paper (Section 4.4).

    z in [-1,1]^m plays the role of the PCE expectation values.
    alpha: tanh sharpening, beta: saturation regulariser, gamma: penalty scale,
    w: (repeat, battery, station) penalty weights.
    Returns (loss, route-choice probabilities p, sharpened values x).
    """
    # sharpen the correlators and map them to [0, 1]
    s = np.tanh(alpha * z)
    x = 0.5 * (1.0 + s)
    # route block -> one categorical distribution per route position
    raw = x[:inst.m_route].reshape(inst.R, inst.N + 1)
    pos = np.clip(raw, 0.0, 1.0) + 1e-12   # small offset keeps every row sum positive
    p = pos / pos.sum(axis=1, keepdims=True)
    # action bits -> continuous target fraction tau in [0.25, 1]
    bits = x[inst.m_route:].reshape(inst.R, 2)
    tau = 0.25 + 0.25 * bits[:, 0] + 0.50 * bits[:, 1]
    tgt = tau * inst.Bmax

    # relaxed battery propagation: loc is the probability of being at each node
    loc = np.zeros(inst.N + 1)
    loc[0] = 1.0
    b = inst.B0
    viol = []            # squared reserve violations of every relaxed state
    exp_profit = 0.0
    n_st = 0.0           # expected number of station events
    C = inst.C
    for r in range(inst.R):
        pr = p[r]
        preal = pr[:inst.N]
        # expected customer reward at this position
        exp_profit += float(pr[:C] @ inst.reward)
        # expected travel energy from the current location distribution
        eE = float((loc @ inst.E_src_real) @ preal)
        arr = b - eE
        viol.append((max(0.0, inst.Bmin - arr) / inst.Bmax) ** 2)
        # expected station profit, weighted by the probability of each station
        pst = pr[C:inst.N]
        u = float(pst.sum())
        sp = max(0.0, arr - tgt[r]) * inst.dis - max(0.0, tgt[r] - arr) * inst.chg
        exp_profit += float(pst @ sp)
        n_st += u
        # departure battery moves towards the target with the station probability
        b = arr + u * (tgt[r] - arr)
        viol.append((max(0.0, inst.Bmin - b) / inst.Bmax) ** 2)
        # PAD keeps the vehicle where it is; otherwise it moves to the chosen node
        pad = pr[inst.N]
        loc = pad * loc
        loc[1:] += preal
    # final leg to END
    fin = b - float(loc @ inst.E_src_end)
    viol.append((max(0.0, inst.Bmin - fin) / inst.Bmax) ** 2)
    bat = float(np.mean(viol))                       # battery penalty

    # repeat penalty: probability mass of the same customer at two positions
    pairs = math.comb(inst.R, 2)
    colsum = p[:, :C].sum(axis=0)
    rep = float(np.sum((colsum ** 2 - (p[:, :C] ** 2).sum(axis=0)) / 2.0)) / pairs
    # station penalty: expected station events above the S + 1 allowance
    sta = (max(0.0, n_st - inst.limit) / max(1, C)) ** 2
    # PAD-ordering term: encourages PAD to appear only at the end of the route
    padc = p[:, inst.N]
    later_real = 1.0 - padc
    # sum_{r<t} pad_r * (1 - pad_t)
    suffix = np.cumsum(later_real[::-1])[::-1]
    padgap = float(np.sum(padc[:-1] * suffix[1:])) / pairs
    # normalised profit and saturation regulariser
    nprof = min(exp_profit, inst.ceiling) / inst.ceiling
    reg = beta * float(np.mean(s ** 2) ** 2)
    # total loss (lambda_pad = 0.05)
    total = -nprof + gamma * (w[0] * rep + w[1] * bat + w[2] * sta) + 0.05 * padgap + reg
    return total, p, x


def decode(inst, p, x):
    """Independent decoder: largest probability per position, action bits at 0.5."""
    # reversed stable argsort: exact ties go to the highest choice index
    choice = [int(np.argsort(row)[::-1][0]) for row in p]
    # choice column j<N -> physical node j+1 ; column N -> PAD
    slots = tuple(c + 1 if c < inst.N else inst.PAD for c in choice)
    bits = x[inst.m_route:].reshape(inst.R, 2)
    # two bits -> action code 0..3 (index into TARGETS)
    acts = tuple(int(b0 >= 0.5) + 2 * int(b1 >= 0.5) for b0, b1 in bits)
    return slots, acts
