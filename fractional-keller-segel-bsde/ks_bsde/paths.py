# Forward paths (2.25)-(2.27), Sec. 2.4
# step k goes from t_k = T - k h to t_{k+1} = t_k - h (backward in PDE time)
import math

import torch

from .levy import sample_big_jumps


class Paths:
    def __init__(self, X, times, start_step, end_step, stopped, dW, jumps, n_jumps):
        self.X = X                    # positions, shape (K+1, n, d)
        self.times = times            # t_k, shape (K+1,)
        self.start_step = start_step  # k_s
        self.end_step = end_step      # k_e (K, or the step where the path left |x| < RF)
        self.stopped = stopped        # True if the path left |x| < RF
        self.dW = dW                  # Brownian increments, shape (K, n, d)
        self.jumps = jumps            # jump sizes zeta_{k,j}, shape (K, n, N_max, d), 0 in unused slots
        self.n_jumps = n_jumps        # N_k, shape (K, n)


def inside_far_field(cfg, x):
    return x.norm(dim=-1) < cfg.RF


# rho * omega, omega uniform on the sphere, rho ~ U(0, radius)
def sample_in_ball(cfg, n, radius):
    v = torch.randn(n, cfg.dim, device=cfg.device)
    return v / v.norm(dim=1, keepdim=True) * (radius * torch.rand(n, 1, device=cfg.device))


def time_grid(cfg, n_steps):
    h = cfg.T / n_steps
    return cfg.T - h * torch.arange(n_steps + 1, device=cfg.device, dtype=torch.float32)


# n paths of (2.25), start step k_s, start point in |x| < 1.5 R0, stopped at |x| >= RF
def sample_paths(cfg, n, n_steps):
    device = cfg.device
    dim = cfg.dim
    jump_cap = cfg.jump_cap
    h = cfg.T / n_steps

    # start step: 0 with probability frac_start_T, otherwise uniform on {0, ..., K-1}
    start_step = torch.randint(0, n_steps, (n,), device=device)
    at_T = torch.rand(n, device=device) < cfg.frac_start_T
    start_step = torch.where(at_T, torch.zeros_like(start_step), start_step)

    X = torch.empty(n_steps + 1, n, dim, device=device)
    X[0] = sample_in_ball(cfg, n, cfg.R_train)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    end_step = torch.full((n,), n_steps, dtype=torch.long, device=device)
    dW = torch.zeros(n_steps, n, dim, device=device)
    jumps = torch.zeros(n_steps, n, jump_cap, dim, device=device)
    n_jumps = torch.zeros(n_steps, n, dtype=torch.long, device=device)
    slots = torch.arange(jump_cap, device=device).unsqueeze(0)      # 0, 1, ..., N_max - 1 as a row

    for k in range(n_steps):
        moving = alive & (start_step <= k)
        moving_f = moving.to(X.dtype).unsqueeze(-1)
        dW[k] = math.sqrt(h) * torch.randn(n, dim, device=device) * moving_f
        rate = torch.full((n,), cfg.lam * h, device=device)
        n_jumps[k] = torch.poisson(rate).long().clamp(max=jump_cap) * moving.long()
        # slot j of path p is used if j < N_k of path p
        used = (slots < n_jumps[k].unsqueeze(1)).to(X.dtype).unsqueeze(-1)
        jumps[k] = sample_big_jumps(cfg, (n, jump_cap)) * used
        X_new = X[k] + cfg.sigma_r * dW[k] + jumps[k].sum(1)
        X[k + 1] = torch.where(moving.unsqueeze(-1), X_new, X[k])
        outside = torch.logical_not(inside_far_field(cfg, X_new))
        left = moving & outside
        end_step = torch.where(left, torch.full_like(end_step, k + 1), end_step)
        alive = alive & torch.logical_not(left)

    times = time_grid(cfg, n_steps)
    stopped = torch.logical_not(alive)
    return Paths(X, times, start_step, end_step, stopped, dW, jumps, n_jumps)


# sum in J_k of (2.27): sum_j [M(t_j, X(eta_j-) + zeta_j) - M(t_j, X(eta_j-))], shape (K, n)
# t_j = t_k - u_j h, X(eta_j-) from (2.26) with a Brownian bridge ending at dW_k
def realized_jumps(cfg, memory_fn, X, times, dW, jumps, n_jumps, h):
    device = cfg.device
    jump_cap = cfg.jump_cap
    n_steps, n = n_jumps.shape
    out = torch.zeros(n_steps, n, device=device, dtype=X.dtype)

    # the (step, path) pairs that have at least one jump
    pairs = torch.nonzero(n_jumps > 0)
    if pairs.shape[0] == 0:
        return out
    k = pairs[:, 0]
    p = pairs[:, 1]
    m = k.shape[0]
    nj = n_jumps[k, p]

    # ordered jump times u_1 < ... < u_{N_k} in (0, 1); unused slots get the value 2
    slot = torch.arange(jump_cap, device=device).unsqueeze(0)
    u_random = torch.rand(m, jump_cap, device=device)
    u_unused = torch.full((m, jump_cap), 2.0, device=device)
    u_all = torch.where(slot < nj.unsqueeze(1), u_random, u_unused)
    u_sorted = torch.sort(u_all, dim=1).values

    dW_k = dW[k, p]
    W_prev = torch.zeros_like(dW_k)
    u_prev = torch.zeros(m, 1, device=device)
    jumps_before = torch.zeros_like(dW_k)
    total = torch.zeros(m, device=device, dtype=X.dtype)

    for j in range(jump_cap):
        active = nj > j
        if not bool(active.any()):
            break
        u_j = u_sorted[:, j:j + 1].clamp(max=1.0)
        # Brownian bridge from (u_prev, W_prev) to (1, dW_k), evaluated at u_j
        remaining = (1.0 - u_prev).clamp(min=1e-12)
        mean = W_prev + (u_j - u_prev) / remaining * (dW_k - W_prev)
        std = (h * (u_j - u_prev) * (1.0 - u_j) / remaining).clamp(min=0).sqrt()
        W_j = mean + std * torch.randn_like(dW_k)

        rows = torch.nonzero(active).squeeze(1)
        before = X[k[rows], p[rows]] + cfg.sigma_r * W_j[rows] + jumps_before[rows]
        t_j = times[k[rows]] - u_j[rows, 0] * h
        after = before + jumps[k[rows], p[rows], j]
        M_after = memory_fn(t_j, after)
        M_before = memory_fn(t_j, before)
        # total[rows] += M_after - M_before
        total = total.index_add(0, rows, M_after - M_before)

        active_f = active.to(dW_k.dtype).unsqueeze(-1)
        jumps_before = jumps_before + active_f * jumps[k, p, j]
        W_prev = active_f * W_j + (1 - active_f) * W_prev
        u_prev = active_f * u_j + (1 - active_f) * u_prev

    out[k, p] = total
    return out
