# Training loss L_o + L_b, (2.27)-(2.34)
import torch

from .chemotaxis import chemotactic_term
from .gaussian import initial_density
from .levy import sample_big_jumps
from .network import evaluate, memory_far_field, MemoryFunction, DensityFunction
from .paths import inside_far_field, realized_jumps


# mode loss L_o (2.33)
def mode_loss(cfg, net, fields, valid, n_valid):
    # mode equations d/dt phi_i + s_i phi_i = P
    residual = (fields.dmodes_dt + cfg.rates * fields.modes - fields.density.unsqueeze(-1)) * cfg.mode_scale
    loss_modes = (residual ** 2).mean(-1)

    # chi equation d/dt chi = G(P), at N_chi random points
    valid_index = torch.nonzero(valid > 0).squeeze(1)
    order = torch.randperm(valid_index.numel(), device=cfg.device)
    pick = order[:cfg.n_chi]
    idx = valid_index[pick]

    density_fn = DensityFunction(cfg, net)
    P_pick = fields.density[idx].detach()
    grad_P_pick = fields.grad_density[idx].detach()
    x_pick = fields.x[idx].detach()
    t_pick = fields.t[idx].detach()
    G = chemotactic_term(cfg, P_pick, grad_P_pick, x_pick, t_pick, density_fn, cfg.n_pairs).detach()
    loss_chi = (fields.dchi_dt[idx] - G) ** 2
    return (loss_modes * valid).sum() / n_valid + loss_chi.mean()


# non-stiff source Q^ns
def driver(cfg, P0, phi, chi, source):
    w_slow = cfg.w_slow
    slow_modes = (cfg.weights_slow * cfg.rates * phi[:-1]).sum(-1)
    return w_slow * P0[:-1] - slow_modes - w_slow * chi[:-1] + w_slow * source[:-1]


# k0 uniform on {k_s, ..., k_e - 1}
def draw_k0(cfg, start, end, n):
    u = (torch.arange(n, device=cfg.device) + torch.rand(n, device=cfg.device)) / n
    u = u[torch.randperm(n, device=cfg.device)]
    span = (end - start).clamp(min=1)
    return start + torch.minimum((u * span.to(u.dtype)).long(), span - 1)


# BSDE loss L_b (2.30), on the first N_b paths
def bsde_loss(cfg, net, paths, fields_M, Q_ns, phi, grad_M, h):
    n_steps = paths.X.shape[0] - 1
    nb = min(cfg.n_paths_bsde, paths.X.shape[1])
    X = paths.X[:, :nb]
    M = fields_M[:, :nb]
    Q = Q_ns[:, :nb]
    start = paths.start_step[:nb]
    end = paths.end_step[:nb]
    stopped = paths.stopped[:nb]
    dW = paths.dW[:, :nb]
    M_left = M[:-1]
    t_left = paths.times[:-1].unsqueeze(1).expand(n_steps, nb)

    # Brownian term
    brownian = cfg.sigma_r * (grad_M[:-1, :nb] * dW).sum(-1)

    # stiff modes, integrated exactly in time
    t_next = paths.times[1:].unsqueeze(1).expand(n_steps, nb).reshape(-1)
    out_next = net(t_next, X[:-1].reshape(-1, cfg.dim))
    phi_next = out_next[:, :cfg.n_modes].reshape(n_steps, nb, cfg.n_modes)
    stiff = (cfg.weights_stiff * (phi[:-1, :nb] - phi_next)).sum(-1)

    # jump term J_k: jumps minus compensator
    if cfg.classical:
        jump = torch.zeros_like(M_left)
        compensator = torch.zeros_like(M_left)
    else:
        memory_fn = MemoryFunction(cfg, net)
        jump = realized_jumps(cfg, memory_fn, X, paths.times, dW, paths.jumps[:, :nb], paths.n_jumps[:, :nb], h)
        zeta = sample_big_jumps(cfg, (n_steps, nb, cfg.n_comp))
        t_comp = t_left.unsqueeze(-1).expand(n_steps, nb, cfg.n_comp).reshape(-1)
        x_comp = (X[:-1].unsqueeze(2) + zeta).reshape(-1, cfg.dim)
        M_comp = memory_far_field(cfg, net, t_comp, x_comp).reshape(n_steps, nb, cfg.n_comp)
        compensator = h * cfg.lam * (M_comp - M_left.unsqueeze(-1)).mean(-1)

    # sum of (2.27) from k0 to k_e - 1
    k0 = draw_k0(cfg, start, end, nb)
    k = torch.arange(n_steps, device=cfg.device).unsqueeze(1)
    in_sum = ((k >= k0.unsqueeze(0)) & (k < end.unsqueeze(0))).to(M.dtype)
    # M at step k0 and at the end step of each path
    path = torch.arange(nb, device=cfg.device)
    M_k0 = M[k0, path]
    M_at_end = M[end, path]
    # exact end value: 0
    M_end = torch.where(stopped, torch.zeros_like(M_k0), M_at_end)
    Y_end = M_k0 - h * (Q * in_sum).sum(0) - (stiff * in_sum).sum(0)
    Y_end = Y_end + ((brownian + jump - compensator) * in_sum).sum(0) - M_end
    return (Y_end ** 2).mean()


def losses(cfg, problem, net, paths):
    n_steps = paths.X.shape[0] - 1
    n = paths.X.shape[1]
    h = cfg.T / n_steps
    t_all = paths.times.unsqueeze(1).expand(n_steps + 1, n).reshape(-1)
    x_all = paths.X.reshape(-1, cfg.dim)
    fields = evaluate(cfg, net, t_all, x_all)

    # path points inside the far field
    k = torch.arange(n_steps + 1, device=cfg.device).unsqueeze(1)
    start = paths.start_step.unsqueeze(0)
    end = paths.end_step.unsqueeze(0)
    on_path = (k >= start) & ((k < end) | ((k == end) & ~paths.stopped.unsqueeze(0)))
    valid = (on_path & inside_far_field(cfg, paths.X)).reshape(-1).to(fields.density.dtype)
    n_valid = valid.sum().clamp(min=1)

    loss_o = mode_loss(cfg, net, fields, valid, n_valid)

    shape = (n_steps + 1, n)
    P0 = initial_density(cfg, fields.x).reshape(shape)
    with torch.no_grad():
        source = problem.integrated_source(fields.t, fields.x).reshape(shape)
    phi = fields.modes.reshape(n_steps + 1, n, cfg.n_modes)
    M = fields.memory.reshape(shape)
    chi = fields.chi.reshape(shape)
    grad_M = fields.grad_memory.reshape(n_steps + 1, n, cfg.dim)
    Q_ns = driver(cfg, P0, phi, chi, source)
    loss_b = bsde_loss(cfg, net, paths, M, Q_ns, phi, grad_M, h)
    return loss_o, loss_b
