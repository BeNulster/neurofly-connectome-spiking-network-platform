"""Wiring controls: randomised versions of connectome projections.

``degree_preserving_shuffle`` keeps, for every postsynaptic neuron, its list of
synapse counts (so its number of distinct inputs and total input synapses are
unchanged) but reassigns *which* presynaptic neurons provide them, uniformly at
random without replacement (no presynaptic neuron appears twice on the same
postsynaptic neuron).  The sign of each connection follows its new presynaptic
neuron (signs are a property of the presynaptic transmitter).  Presynaptic
out-degrees are *not* preserved: the control removes both the specific
pairing of inputs and any biased input frequencies (e.g. over-represented
glomeruli).  This is an *artificial* control, not biological data.
"""
from __future__ import annotations

import numpy as np

__all__ = ["degree_preserving_shuffle"]


def degree_preserving_shuffle(pre, post, n_syn, sign, n_pre: int, seed: int):
    """Return (pre', post, n_syn, sign') with presynaptic partners reassigned per postsynaptic neuron.

    Parameters
    ----------
    pre, post : int arrays, one entry per connection (neuron pair).
    n_syn : synapse counts per connection (kept, attached to the same postsynaptic neuron).
    sign : +1/-1 per connection; must be constant per presynaptic neuron.
    n_pre : number of presynaptic neurons available.
    seed : RNG seed (deterministic).
    """
    pre = np.asarray(pre, dtype=np.int64)
    post = np.asarray(post, dtype=np.int64)
    n_syn = np.asarray(n_syn, dtype=float)
    sign = np.asarray(sign, dtype=float)
    sign_of_pre = np.zeros(n_pre)
    sign_of_pre[pre] = sign
    if not np.array_equal(sign_of_pre[pre], sign):
        raise ValueError("sign must be constant per presynaptic neuron")
    # presynaptic neurons without any connection in this projection: assume excitatory (+1) if drawn
    unseen = np.setdiff1d(np.arange(n_pre), pre)
    sign_of_pre[unseen] = 1.0
    rng = np.random.default_rng(seed)
    order = np.argsort(post, kind="stable")
    new_pre = np.empty_like(pre)
    starts = np.flatnonzero(np.r_[True, np.diff(post[order]) != 0])
    ends = np.r_[starts[1:], len(order)]
    for s, e in zip(starts, ends):
        k = e - s
        if k > n_pre:
            raise ValueError("a postsynaptic neuron has more inputs than there are presynaptic neurons")
        new_pre[order[s:e]] = rng.choice(n_pre, size=k, replace=False)
    return new_pre, post.copy(), n_syn.copy(), sign_of_pre[new_pre]
