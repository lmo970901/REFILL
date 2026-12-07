"""
Question-dependent selection budgets (the token ranking is unchanged).

A rule receives the normalised visual-token scores of the candidates `agg`
(they sum to 1: text and generated tokens are not in the denominator) and
the image-token index of each candidate `idx`, and returns the positions in
`agg` to keep.

    fixed(k)          the top k                         (the current method)
    cum(tau)          the fewest top tokens whose score reaches tau of the
                      candidates' total: K(q) = min{k : sum_{i<=k} p_(i) >= tau}
    tile_cum(r, tau)  high-res tiles whose score is at least r x the best
                      tile, plus the thumbnail, form the region; inside it,
                      cum(tau) on the region's own (re-normalised) scores
"""

import torch

TOK = 256


def fixed(k):
    def rule(agg, idx):
        return torch.topk(agg, max(1, min(int(k), agg.numel()))).indices
    return rule


def _cum_count(s, tau):
    s = torch.sort(s, descending=True).values
    cs = torch.cumsum(s, 0) / s.sum().clamp(min=1e-12)
    return int((cs < tau).sum()) + 1


def cum(tau):
    def rule(agg, idx):
        k = max(1, min(_cum_count(agg, tau), agg.numel()))
        return torch.topk(agg, k).indices
    return rule


def tile_cum(r, tau, n_tiles=None):
    """n_tiles: tiles of the whole image (thumbnail last); if None, inferred
    from the candidates (wrong when the pool dropped the whole thumbnail)"""
    def rule(agg, idx):
        tiles = (idx // TOK).long()
        n_t = int(n_tiles) if n_tiles else int(tiles.max()) + 1
        tsum = torch.zeros(n_t, device=agg.device, dtype=agg.dtype)
        tsum.scatter_add_(0, tiles, agg)
        keep_t = torch.zeros(n_t, dtype=torch.bool, device=agg.device)
        if n_t > 1:
            hr = tsum[:-1]
            keep_t[:-1] = hr >= r * hr.max()
            keep_t[-1] = True                      # thumbnail (last tile)
        else:
            keep_t[:] = True
        region = torch.nonzero(keep_t[tiles]).squeeze(1)
        sub = agg[region]
        k = max(1, min(_cum_count(sub, tau), sub.numel()))
        return region[torch.topk(sub, k).indices]
    return rule


def tokmatch(r, n_tiles=None):
    """the same number of tokens tile_cum(r, 1.0) would keep for this
    question, but chosen as the token top-k: same per-question budget, no
    tile grouping"""
    tile = tile_cum(r, 1.0, n_tiles)

    def rule(agg, idx):
        k = int(tile(agg, idx).numel())
        return torch.topk(agg, max(1, min(k, agg.numel()))).indices
    return rule


def _pick_groups(agg, gid, k):
    """keep whole groups by summed score until at least k tokens"""
    uniq, inv = torch.unique(gid, return_inverse=True)
    gs = torch.zeros(uniq.numel(), device=agg.device, dtype=agg.dtype)
    gs.scatter_add_(0, inv, agg)
    cnt = torch.zeros(uniq.numel(), device=agg.device, dtype=agg.dtype)
    cnt.scatter_add_(0, inv, torch.ones_like(agg))
    order = torch.argsort(gs, descending=True)
    cum = torch.cumsum(cnt[order], 0)
    nb = int(torch.searchsorted(cum, torch.tensor(float(k), device=agg.device,
                                                   dtype=cum.dtype))) + 1
    chosen = torch.zeros(uniq.numel(), dtype=torch.bool, device=agg.device)
    chosen[order[:min(nb, uniq.numel())]] = True
    return torch.nonzero(chosen[inv]).squeeze(1)


def block(bh, bw, k):
    """spatial blocks of bh x bw tokens inside each 16 x 16 tile"""
    def rule(agg, idx):
        t, p = (idx // TOK).long(), (idx % TOK).long()
        r, c = p // 16, p % 16
        nbw = 16 // bw
        gid = t * ((16 // bh) * nbw) + (r // bh) * nbw + (c // bw)
        return _pick_groups(agg, gid, k)
    return rule


def kvpage(size, k):
    """pages of `size` consecutive rows in the cache's storage order"""
    def rule(agg, idx):
        gid = torch.arange(agg.numel(), device=agg.device) // size
        return _pick_groups(agg, gid, k)
    return rule


def parse(spec):
    """'fixed:0.25' (fraction of the image), 'cum:0.7', 'tile:0.5:0.8'"""
    kind, *vals = spec.split(":")
    return kind, [float(v) for v in vals]
