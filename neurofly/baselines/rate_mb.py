"""Rate-based mushroom-body abstraction (artificial baseline).

Inputs (channel activations in [0, 1]) are expanded onto ``n_units`` binary
"Kenyon" units, each summing ``k_in`` randomly chosen channels; a
k-winners-take-all step keeps the ``sparsity`` fraction most driven units
active (a stand-in for APL feedback).  The output is the sum of the active
units' weights (initially 1).  Learning applies the same depression rule as
the spiking model in rate form: when an input is paired with reinforcement,
each active unit's weight is multiplied by (1 - eta).  The choice rule is the
same: the stimulus with the lower output is chosen.  No spikes, no noise.
"""
from __future__ import annotations

import numpy as np

__all__ = ["RateMB"]


class RateMB:
    def __init__(self, n_in: int, n_units: int, k_in: int = 6, sparsity: float = 0.075, eta: float = 0.1,
                 seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W = np.zeros((n_in, n_units))
        for u in range(n_units):
            self.W[rng.choice(n_in, k_in, replace=False), u] = 1.0
        self.k = max(1, int(round(sparsity * n_units)))
        self.eta = float(eta)
        self.n_units = n_units
        self.params = {"n_in": n_in, "n_units": n_units, "k_in": k_in, "sparsity": sparsity, "eta": eta, "seed": seed}

    def code(self, X) -> np.ndarray:
        """Binary k-WTA code (N, n_units); ties at the threshold broken by unit index (deterministic)."""
        h = np.asarray(X, float) @ self.W
        idx = np.argsort(-h, axis=1, kind="stable")[:, : self.k]
        out = np.zeros_like(h, dtype=bool)
        np.put_along_axis(out, idx, True, axis=1)
        return out

    def train_and_test(self, paired_inputs: list, test_pairs: dict) -> dict:
        """paired_inputs: list over pairings of (B, n_in) arrays presented with reinforcement.
        test_pairs: name -> (X_a (B, T, n_in), X_b (B, T, n_in)).  Returns outputs per test set."""
        B = paired_inputs[0].shape[0]
        w = np.ones((B, self.n_units))
        for X in paired_inputs:
            w *= 1.0 - self.eta * self.code(X)
        out = {}
        for name, (Xa, Xb) in test_pairs.items():
            T = Xa.shape[1]
            ca = self.code(Xa.reshape(B * T, -1)).reshape(B, T, -1)
            cb = self.code(Xb.reshape(B * T, -1)).reshape(B, T, -1)
            out[name] = ((ca * w[:, None, :]).sum(-1), (cb * w[:, None, :]).sum(-1))
        return out
