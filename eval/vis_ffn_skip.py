"""
First-turn visual FFN skip.

In the chosen layers the image rows bypass the FFN (their residual stream
passes through unchanged after attention); text rows and attention are
untouched, and the image tokens keep their place and original positions.
Only switched on around the first turn's prefill below L; decode steps
(one row) and every other path run the normal FFN.

The skip changes every later layer's state, so the reusable cache must be
rebuilt from the first skipped layer: the latency script saves that layer's
input and its background completion recomputes from there (exact again).

    sk = VisFFNSkip(layers, "12-19")      # layers 12..19 inclusive
    with sk.on(lo, hi):                   # image rows lo..hi-1
        ... prefill ...
"""

from contextlib import contextmanager

import torch


def parse_span(spec):
    a, b = (int(x) for x in spec.split("-"))
    return set(range(a, b + 1)), a


class VisFFNSkip:
    def __init__(self, layers, spec):
        self.layers_set, self.first = parse_span(spec)
        self.tag = f"f{spec}"
        self.active = False
        self.lo = self.hi = 0
        for i, layer in enumerate(layers):
            if i in self.layers_set:
                layer.mlp.forward = self._wrap(layer.mlp.forward)

    def _wrap(self, orig):
        def forward(x, *a, **k):
            if not self.active or x.dim() != 3 or x.shape[1] < self.hi:
                return orig(x, *a, **k)
            T = x.shape[1]
            keep = torch.cat([torch.arange(0, self.lo, device=x.device),
                              torch.arange(self.hi, T, device=x.device)])
            y = torch.zeros_like(x)
            if keep.numel():
                y[:, keep] = orig(x[:, keep], *a, **k)
            return y
        return forward

    @contextmanager
    def on(self, lo, hi):
        self.active, self.lo, self.hi = True, int(lo), int(hi)
        try:
            yield self
        finally:
            self.active = False
