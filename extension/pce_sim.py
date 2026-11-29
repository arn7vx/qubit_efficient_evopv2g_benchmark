"""Fast numpy statevector simulation of the PCE brickwork circuit and of
same-axis k-body Pauli correlators, following the circuit and label
conventions described in the manuscript (Section 4.3).

Qubit j corresponds to bit j of the basis index (little-endian, as in Qiskit).
Gate conventions: R_P(t) = exp(-i t P / 2), R_PP(t) = exp(-i t P(x)P / 2).
"""
import math
from itertools import combinations
import numpy as np


def min_qubits(m, k):
    """Smallest q with 3 * C(q, k) >= m (three same-axis strings per k-qubit support)."""
    q = k
    while 3 * math.comb(q, k) < m:
        q += 1
    return q


class PCECircuit:
    """PCE circuit for m logical variables at compression order k.

    Attributes: q qubits, L layers, p trainable parameters, labels (the m Pauli
    strings), two_qubit_gates (count used in the resource table).
    """

    def __init__(self, m, k):
        self.m, self.k = m, k
        self.q = q = min_qubits(m, k)
        self.L = math.ceil(m ** (1.0 - 1.0 / k))   # number of individual layers
        dim = 1 << q
        idx = np.arange(dim)
        # precomputed bit tables for fast gate application
        self.bits = ((idx[None, :] >> np.arange(q)[:, None]) & 1)            # (q, dim)
        self.zsign = 1 - 2 * self.bits                                         # +1 for |0>
        self.flip1 = [idx ^ (1 << j) for j in range(q)]                        # index map of X on qubit j
        # layer structure: single-qubit and entangling layers alternate.
        # Each entry is (gate, targets, index of its first parameter).
        self.layers = []
        n_par = 0
        single = ent = 0
        for layer in range(self.L):
            if layer % 2 == 0:
                # single-qubit layer, cycling Rx, Ry, Rz on every qubit
                gate = ("rx", "ry", "rz")[single % 3]
                self.layers.append((gate, list(range(q)), n_par))
                n_par += q
                single += 1
            else:
                # entangling layer, cycling Rxx, Ryy, Rzz on nearest neighbours,
                # with the pair offset alternating to form a brickwork
                gate = ("rxx", "ryy", "rzz")[ent % 3]
                off = ent % 2
                pairs = [(a, a + 1) for a in range(off, q - 1, 2)]
                self.layers.append((gate, pairs, n_par))
                n_par += len(pairs)
                ent += 1
        self.p = n_par   # every gate has its own trainable angle
        self.two_qubit_gates = sum(len(t) for g, t, _ in self.layers if g in ("rxx", "ryy", "rzz"))
        # index map of X(x)X on each entangled pair
        self.flip2 = {}
        for g, t, _ in self.layers:
            if g in ("rxx", "ryy", "rzz"):
                for a, b in t:
                    self.flip2[(a, b)] = idx ^ (1 << a) ^ (1 << b)
        # labels: axis X, Y, Z; supports lexicographic; first m used
        labels = []
        for ax in "XYZ":
            for sup in combinations(range(q), k):
                labels.append((ax, sup))
        self.labels = labels[:m]
        # correlator sign matrices per axis on the rotated computational basis:
        # <P> = sum_i prob_i * prod_{j in support} (+1 or -1 for bit j of i)
        self.axis_rows = {}
        for ax in "XYZ":
            rows = [i for i, (a, _) in enumerate(self.labels) if a == ax]
            if rows:
                M = np.ones((len(rows), dim))
                for r, i in enumerate(rows):
                    for j in self.labels[i][1]:
                        M[r] *= self.zsign[j]
                self.axis_rows[ax] = (np.array(rows), M)
        # basis rotations: X -> H, Y -> H S^dagger
        h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
        sdg = np.diag([1, -1j])
        self.rot = {"X": h.astype(complex), "Y": h @ sdg, "Z": None}

    def state(self, theta):
        """Statevector |psi(theta)> prepared from |0...0>."""
        q = self.q
        psi = np.zeros(1 << q, complex)
        psi[0] = 1.0
        for g, targets, start in self.layers:
            if g in ("rx", "ry", "rz"):
                for j in targets:
                    t = theta[start + j]
                    c, s = math.cos(t / 2), math.sin(t / 2)
                    if g == "rz":
                        # diagonal phase
                        psi = psi * np.exp(-0.5j * t * self.zsign[j])
                    elif g == "rx":
                        psi = c * psi - 1j * s * psi[self.flip1[j]]
                    else:  # ry: c psi + s * sign * psi[flip], sign = -1 for bit 0
                        psi = c * psi - s * self.zsign[j] * psi[self.flip1[j]]
            else:
                for n, (a, b) in enumerate(targets):
                    t = theta[start + n]
                    c, s = math.cos(t / 2), math.sin(t / 2)
                    if g == "rzz":
                        # diagonal two-qubit phase
                        psi = psi * np.exp(-0.5j * t * self.zsign[a] * self.zsign[b])
                    elif g == "rxx":
                        psi = c * psi - 1j * s * psi[self.flip2[(a, b)]]
                    else:  # ryy: Y_a Y_b psi = -sign_a sign_b psi[flip]
                        psi = c * psi + 1j * s * self.zsign[a] * self.zsign[b] * psi[self.flip2[(a, b)]]
        return psi

    def rotated_probs(self, psi):
        """Outcome probabilities in each of the three measurement settings (X, Y, Z bases)."""
        out = {}
        q = self.q
        for ax in self.axis_rows:
            if ax == "Z":
                out[ax] = np.abs(psi) ** 2
                continue
            # apply the single-qubit basis change to every qubit, then take |amplitude|^2
            U = self.rot[ax]
            t = psi.reshape([2] * q)  # axis 0 = most significant qubit (q-1)
            for j in range(q):
                axis = q - 1 - j
                t = np.moveaxis(np.tensordot(U, t, axes=([1], [axis])), 0, axis)
            out[ax] = np.abs(t.reshape(-1)) ** 2
        return out

    def expectations(self, theta, shots=None, rng=None, fidelity=1.0):
        """Return the m correlators z_i = <psi|P_i|psi>.

        shots=None gives exact values; otherwise each setting is sampled with
        `shots` measurements using `rng`.
        fidelity < 1 applies a global depolarising channel, p -> F p + (1 - F) / 2^q,
        which scales every non-identity Pauli expectation by F."""
        psi = self.state(theta)
        probs = self.rotated_probs(psi)
        z = np.empty(self.m)
        dim = 1 << self.q
        for ax, (rows, M) in self.axis_rows.items():
            p = probs[ax]
            if fidelity < 1.0:
                p = fidelity * p + (1.0 - fidelity) / dim
            if shots is not None:
                # finite-shot estimate: multinomial sample of the outcome distribution
                counts = rng.multinomial(shots, p / p.sum())
                p = counts / shots
            # all correlators of this axis from the same measurement setting
            z[rows] = M @ p
        return z
