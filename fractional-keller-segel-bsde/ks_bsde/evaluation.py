# Errors, profiles and diagnostics of a trained network (Sec. 3.1)
import numpy as np
import torch

from .chemotaxis import random_walk_points
from .gaussian import initial_density, grad_initial_density
from .levy import fraclap_mc
from .network import evaluate, density_and_grad, memory_far_field, density_only
from .paths import sample_in_ball


# M(T, y) as a function of y only
class MemoryAtT:
    def __init__(self, cfg, net):
        self.cfg = cfg
        self.net = net
        self.t_T = torch.full((1,), cfg.T, device=cfg.device)

    def __call__(self, y):
        t = self.t_T.expand(y.shape[0])
        return memory_far_field(self.cfg, self.net, t, y)


# P(t, x)
class DensityValue:
    def __init__(self, cfg, net):
        self.cfg = cfg
        self.net = net

    def __call__(self, t, x):
        fields = evaluate(self.cfg, self.net, t, x)
        return fields.density.detach()


# |a - b| / |b| in the L2 norm
def relative_error(a, b):
    return (torch.norm(a - b) / torch.norm(b)).item()


# P(T, 0), and the check value P0 - (-Lap)^gamma M / Gamma(alpha) - chi + I_t f
def value_at_T0(cfg, problem, net, with_check=False):
    t = torch.full((1,), cfg.T, device=cfg.device)
    x = torch.zeros(1, cfg.dim, device=cfg.device)
    fields = evaluate(cfg, net, t, x)
    P = fields.density.item()
    if not with_check:
        return P, float("nan")
    with torch.no_grad():
        memory_fn = MemoryAtT(cfg, net)
        fraclap_M = fraclap_mc(cfg, memory_fn, x[0], cfg.n_fraclap)
        check = initial_density(cfg, x) - fraclap_M / cfg.gamma_alpha - fields.chi.detach()
        check = check + problem.integrated_source(t, x)
    return P, check.item()


# e_L2 of (3.1)
def global_error(cfg, problem, net, n_samples=4096, monitor=None):
    if problem.free and monitor is not None:
        density_fn = DensityValue(cfg, net)
        return monitor.global_error(density_fn, n_samples)
    if problem.free:
        return float("nan")
    t = cfg.T * torch.rand(n_samples, device=cfg.device)
    x = sample_in_ball(cfg, n_samples, cfg.R0)
    P = evaluate(cfg, net, t, x).density
    with torch.no_grad():
        exact = problem.exact_density(t, x)
        return (torch.norm(P.detach() - exact) / torch.norm(exact)).item()


def x1_axis(cfg, s):
    x = torch.zeros(s.numel(), cfg.dim, device=cfg.device)
    x[:, 0] = s
    return x


# errors of c and grad c at t = T (Table 5)
def chemical_diagnostics(cfg, problem, net, n_points, n_pairs):
    nan = float("nan")
    if not problem.has_exact_chemical:
        return [nan, nan], [nan, nan]

    x = sample_in_ball(cfg, n_points, cfg.R0)
    c_net = []
    grad_c_net = []
    c_from_exact = []
    grad_c_from_exact = []
    factor = 1 + cfg.test_eps * cfg.T ** problem.beta
    for i in range(0, n_points, 32):
        xi = x[i:i + 32]
        m = xi.shape[0]
        y = random_walk_points(cfg, xi, n_pairs)
        t_y = torch.full((y.shape[0],), cfg.T, device=cfg.device)
        P_y, grad_P_y = density_and_grad(cfg, net, t_y, y, keep_graph=False)
        c_net.append(P_y.detach().reshape(m, -1).mean(1) / cfg.mu)
        grad_c_net.append(grad_P_y.detach().reshape(m, 2 * n_pairs, cfg.dim).mean(1) / cfg.mu)
        with torch.no_grad():
            P_exact = problem.exact_density(t_y, y)
            grad_P_exact = factor * grad_initial_density(cfg, y)
            c_from_exact.append(P_exact.reshape(m, -1).mean(1) / cfg.mu)
            grad_c_from_exact.append(grad_P_exact.reshape(m, 2 * n_pairs, cfg.dim).mean(1) / cfg.mu)
    c_net = torch.cat(c_net)
    grad_c_net = torch.cat(grad_c_net)
    c_from_exact = torch.cat(c_from_exact)
    grad_c_from_exact = torch.cat(grad_c_from_exact)

    with torch.no_grad():
        c_exact, grad_c_exact = problem.exact_chemical_T(x)
        error_c_net = relative_error(c_net, c_exact)
        error_c_from_exact = relative_error(c_from_exact, c_exact)
        error_grad_c_net = relative_error(grad_c_net, grad_c_exact)
        error_grad_c_from_exact = relative_error(grad_c_from_exact, grad_c_exact)
        errors_c = [error_c_net, error_c_from_exact]
        errors_grad_c = [error_grad_c_net, error_grad_c_from_exact]
        return errors_c, errors_grad_c


# errors at six times (Table 5, Sec. 3.3)
def diagnostics(cfg, problem, net):
    T = cfg.T
    times = [0.05 * T, 0.1 * T, 0.25 * T, 0.5 * T, 0.75 * T, T]
    n_points = 8192
    n_points_chemical = 512
    n_pairs = 128
    torch.manual_seed(1234)
    errors_P = []
    errors_chi = []
    errors_mode = []
    for t_value in times:
        x = sample_in_ball(cfg, n_points, cfg.R0)
        t = torch.full((n_points,), t_value, device=cfg.device)
        fields = evaluate(cfg, net, t, x)
        phi = fields.modes.detach()
        chi = fields.chi.detach()
        dphi_dt = fields.dmodes_dt.detach()
        P = fields.density.detach()
        with torch.no_grad():
            error_P, error_chi = problem.diagnostic_errors(t, x, P, chi)
            errors_P.append(error_P)
            errors_chi.append(error_chi)
            # residual of the mode equations d/dt phi_i + s_i phi_i = P
            residual = dphi_dt + cfg.rates * phi - P.unsqueeze(-1)
            rms_residual = residual.pow(2).mean().sqrt()
            rms_P = P.pow(2).mean().sqrt()
            errors_mode.append((rms_residual / rms_P).item())
        del fields
    errors_c, errors_grad_c = chemical_diagnostics(cfg, problem, net, n_points_chemical, n_pairs)
    result = {"times": times, "error_P": errors_P, "error_chi": errors_chi, "error_mode": errors_mode}
    result["error_c"] = errors_c
    result["error_grad_c"] = errors_grad_c
    return result


# P on the x1-axis at five times
def radial_profiles(cfg, problem, net):
    n = 201
    s = torch.linspace(-cfg.R0, cfg.R0, n, device=cfg.device)
    times = [0.0, 0.25 * cfg.T, 0.5 * cfg.T, 0.75 * cfg.T, cfg.T]
    predicted = []
    exact = []
    for t_value in times:
        x = x1_axis(cfg, s)
        t = torch.full((n,), t_value, device=cfg.device)
        predicted.append(evaluate(cfg, net, t, x).density.detach().cpu().numpy())
        with torch.no_grad():
            exact.append(problem.exact_profile(t, x, n))
    return s, times, predicted, exact


# P on 0 <= x1 <= R0 at 21 times (Table 3)
def dense_profiles(cfg, net):
    times = np.linspace(0.0, cfg.T, 21)
    s = torch.linspace(0.0, cfg.R0, 301, device=cfg.device)
    profiles = []
    for t_value in times:
        t = torch.full((s.numel(),), float(t_value), device=cfg.device)
        profiles.append(density_only(cfg, net, t, x1_axis(cfg, s)))
    return times, s, profiles


# d = 2: our P on the (x1, x2) plane at t = T (Figures 11-16)
def plane_profile(cfg, net):
    grid = torch.linspace(-cfg.R0, cfg.R0, 121, device=cfg.device)
    g1, g2 = torch.meshgrid(grid, grid, indexing="ij")
    x = torch.zeros(g1.numel(), cfg.dim, device=cfg.device)
    x[:, 0] = g1.reshape(-1)
    x[:, 1] = g2.reshape(-1)
    t = torch.full((x.shape[0],), cfg.T, device=cfg.device)
    plane_T = density_only(cfg, net, t, x).reshape(121, 121)
    return grid, plane_T
