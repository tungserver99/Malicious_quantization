"""Empirical per-bit quantile transport for signed carrier coordinates."""
import numpy as np
import torch


def _cdf_numpy(values, sorted_values, p0):
    n = len(sorted_values)
    left = np.searchsorted(sorted_values, values, side='left')
    right = np.searchsorted(sorted_values, values, side='right')
    u = ((left + right - 1) * 0.5) / (n - 1)
    u = np.where(values < sorted_values[0], 0., u)
    u = np.where(values > sorted_values[-1], 1., u)
    return np.where(values == 0, 1. - p0, u)


def target_rank(u, p0, rho):
    if p0 >= rho:
        return u
    split = 1. - rho
    return np.where(u <= split, (1. - p0) * u / split,
                    1. - p0 / rho * (1. - u))


def fit(scores, rho):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] < 2 or not np.isfinite(scores).all():
        raise ValueError('Expected a finite [N,K] clean teacher score matrix')
    n, k = scores.shape
    p0 = (scores > 0).mean(axis=0)
    degenerate = np.flatnonzero(p0 == 0).tolist()
    if degenerate:
        raise ValueError(f'Adaptive transport has p0=0 for bits {degenerate}; no smoothing was applied')
    ordered = np.sort(scores, axis=0).T.copy()
    base_u = np.linspace(0., 1., n, dtype=np.float64)
    quantile_u, quantile_x, lengths = [], [], []
    shifts = np.zeros_like(scores)
    for j in range(k):
        x = ordered[j]
        if p0[j] < rho:
            u = np.concatenate((base_u, np.asarray([1. - p0[j]])))
            q = np.concatenate((x, np.asarray([0.])))
            order = np.argsort(u, kind='stable')
            u, q = u[order], q[order]
            keep_u, keep_q = [], []
            start = 0
            while start < len(u):
                end = start + 1
                while end < len(u) and u[end] == u[start]:
                    end += 1
                vals = q[start:end]
                keep_u.append(u[start])
                keep_q.append(0. if np.any(vals == 0.) else float(vals.mean()))
                start = end
            u, q = np.asarray(keep_u), np.asarray(keep_q)
        else:
            u, q = base_u, x
        if np.any(np.diff(u) <= 0) or np.any(np.diff(q) < 0):
            raise ValueError(f'Non-monotone empirical quantile table for bit {j}')
        quantile_u.append(u)
        quantile_x.append(q)
        lengths.append(len(u))
        if p0[j] < rho:
            r = scores[:, j]
            rank = _cdf_numpy(r, x, p0[j])
            goal = target_rank(rank, p0[j], rho)
            shifts[:, j] = np.maximum(0., np.interp(goal, u, q) - np.interp(rank, u, q))
    width = max(lengths)
    table_u = np.empty((k, width), dtype=np.float64)
    table_x = np.empty((k, width), dtype=np.float64)
    for j, length in enumerate(lengths):
        table_u[j, :length] = quantile_u[j]
        table_x[j, :length] = quantile_x[j]
        table_u[j, length:] = quantile_u[j][-1]
        table_x[j, length:] = quantile_x[j][-1]

    stats = []
    for j in range(k):
        col = scores[:, j]
        positive, nonpositive = col[col > 0], col[col <= 0]
        plus = float(positive.mean()) if len(positive) else None
        minus = float(nonpositive.mean()) if len(nonpositive) else None
        mean_clean = float(col.mean())
        mean_target = (mean_clean if p0[j] >= rho else
                       rho * plus + (1. - rho) * minus)
        shift = shifts[:, j]
        stats.append(dict(bit=j, p0=float(p0[j]), mu_plus=plus, mu_minus=minus,
                          clean_mean=mean_clean, theoretical_target_mean=float(mean_target),
                          theoretical_mean_shift=float(mean_target - mean_clean),
                          adaptive_shift_mean=float(shift.mean()),
                          adaptive_shift_rms=float(np.sqrt(np.mean(shift ** 2))),
                          adaptive_shift_min=float(shift.min()), adaptive_shift_max=float(shift.max()),
                          out_of_range_count=int(((col < ordered[j, 0]) | (col > ordered[j, -1])).sum()),
                          ties_at_zero=int((col == 0).sum())))
    return dict(sorted_scores=ordered, p0=p0, quantile_u=table_u, quantile_x=table_x,
                quantile_lengths=np.asarray(lengths, dtype=np.int64), stats=stats,
                shift_mean=shifts.mean(axis=0), shift_rms=np.sqrt(np.mean(shifts ** 2, axis=0)))


class AdaptiveQuantileTransport:
    def __init__(self, table, rho, device='cuda'):
        self.sorted_scores = torch.as_tensor(table['sorted_scores'], device=device, dtype=torch.float32)
        self.p0 = torch.as_tensor(table['p0'], device=device, dtype=torch.float32)
        self.quantile_u = torch.as_tensor(table['quantile_u'], device=device, dtype=torch.float32)
        self.quantile_x = torch.as_tensor(table['quantile_x'], device=device, dtype=torch.float32)
        self.quantile_lengths = torch.as_tensor(table['quantile_lengths'], device=device, dtype=torch.long)
        self.rho = float(rho)

    @torch.no_grad()
    def _quantile(self, bit, u):
        length = int(self.quantile_lengths[bit])
        grid, values = self.quantile_u[bit, :length], self.quantile_x[bit, :length]
        right = torch.searchsorted(grid, u.contiguous(), right=True).clamp(1, length - 1)
        left = right - 1
        u0, u1 = grid[left], grid[right]
        x0, x1 = values[left], values[right]
        frac = ((u - u0) / (u1 - u0).clamp_min(torch.finfo(u.dtype).eps)).clamp(0., 1.)
        return x0 + frac * (x1 - x0)

    @torch.no_grad()
    def __call__(self, signed_clean):
        if signed_clean.ndim != 2 or signed_clean.shape[1] != self.sorted_scores.shape[0]:
            raise ValueError('Expected signed clean scores with shape [B,K]')
        shifts = torch.zeros_like(signed_clean)
        outside = torch.zeros((), device=signed_clean.device, dtype=torch.long)
        n = self.sorted_scores.shape[1]
        for j in range(signed_clean.shape[1]):
            x = signed_clean[:, j].contiguous()
            reference = self.sorted_scores[j]
            outside += ((x < reference[0]) | (x > reference[-1])).sum()
            if self.p0[j] >= self.rho:
                continue
            left = torch.searchsorted(reference, x, right=False)
            right = torch.searchsorted(reference, x, right=True)
            u = (left.float() + right.float() - 1.) * (0.5 / (n - 1))
            u = torch.where(x < reference[0], torch.zeros_like(u), u)
            u = torch.where(x > reference[-1], torch.ones_like(u), u)
            u = torch.where(x == 0, 1. - self.p0[j], u)
            split = 1. - self.rho
            p = self.p0[j]
            goal = torch.where(u <= split, (1. - p) * u / split,
                               1. - p / self.rho * (1. - u))
            shifts[:, j] = (self._quantile(j, goal) - self._quantile(j, u)).clamp_min(0.)
        return shifts, outside
