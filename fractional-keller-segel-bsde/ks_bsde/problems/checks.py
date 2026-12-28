# Checks before training; a failed check stops the run
import math

import numpy as np
import torch
from scipy.special import hyp1f1

from ..chemotaxis import chemotactic_term
from ..gaussian import initial_density, grad_initial_density, fraclap_initial_density
from ..levy import fraclap_mc, sample_big_jumps
from ..losses import driver
from ..paths import sample_paths, realized_jumps


def report(label, error, tol):
    if error < tol:
        status = "PASS"
    else:
        status = "FAIL"
    print(f"  {label:<52} {error:.2e}  {status}")


# random points at |x| = 0.3, 0.8, 1.5 sqrt(d)
def test_points(cfg):
    v = torch.randn(3, cfg.dim, device=cfg.device)
    radii = math.sqrt(cfg.dim) * torch.tensor([[0.3], [0.8], [1.5]], device=cfg.device)
    return v / v.norm(dim=1, keepdim=True) * radii


# P0(y) as a function of y only, for fraclap_mc
class InitialDensityFunction:
    def __init__(self, cfg):
        self.cfg = cfg

    def __call__(self, y):
        return initial_density(self.cfg, y)


# (P*, grad_x P*)(t, y) of the smooth and singular tests, for chemotactic_term
class ExactDensityFunction:
    def __init__(self, cfg, problem):
        self.cfg = cfg
        self.problem = problem

    def __call__(self, t_y, y):
        factor = self.problem.time_factor(t_y)
        P = factor * initial_density(self.cfg, y)
        grad_P = factor.unsqueeze(-1) * grad_initial_density(self.cfg, y)
        return P, grad_P


# (-Lap)^gamma P0: Monte Carlo against the closed form at two points
def check_fraclap(cfg, x):
    P0 = InitialDensityFunction(cfg)
    worst = 0.0
    for j in range(2):
        x0 = x[j]
        mc = fraclap_mc(cfg, P0, x0, cfg.n_mc_test).item()
        closed = fraclap_initial_density(cfg, x0.unsqueeze(0)).item()
        rel = abs(mc - closed) / max(abs(closed), 1e-2)
        worst = max(worst, rel)
        radius = x0.norm().item() / math.sqrt(cfg.dim)
        print(f"    (-Lap)^gamma P0 at |x|/sqrt(d) = {radius:.1f}:"
              f" Monte Carlo {mc:.4f}, closed form {closed:.4f}")
    return worst


# smooth and singular tests
def check_manufactured(cfg, problem):
    cfg_eps = cfg.test_eps
    beta = problem.beta
    a = cfg.a
    t = torch.tensor([0.05, 0.2, 0.5], dtype=torch.float32, device=cfg.device)
    x = test_points(cfg)

    # (i) the source reproduces P*:  P0 - I^alpha[(-Lap)^gamma P*] - I_t[G(P*)] + I_t f = P*
    lhs = initial_density(cfg, x)
    lhs = lhs - problem.frac_integral_time_factor(t) * fraclap_initial_density(cfg, x)
    lhs = lhs - problem.integral_time_factor_squared(t) * problem.chemotactic_profile(x)
    lhs = lhs + problem.integrated_source_closed(t, x)
    error1 = (lhs - problem.exact_density(t, x)).abs().max().item()
    report("(i)   closed-form identity of the source", error1, 1e-5)

    # (ii) Monte Carlo G(P*) by the random-walk formula against the closed form
    xg = x.clone().requires_grad_(True)
    P_exact = problem.exact_density(t, xg)
    grad_P = torch.autograd.grad(P_exact.sum(), xg, create_graph=True)[0]
    exact_density_fn = ExactDensityFunction(cfg, problem)

    G_closed = problem.time_factor(t) ** 2 * problem.chemotactic_profile(x)
    scale = G_closed.abs().max().item()
    with torch.no_grad():
        n_pairs = int(min(200000, 2e6 / cfg.dim))
        G_mc = chemotactic_term(cfg, P_exact.detach(), grad_P.detach(), x, t, exact_density_fn, n_pairs)
        error2 = (G_mc - G_closed).abs().max().item() / scale
        # spread of the estimate with the n_pairs of training
        repeats = 256
        G_noisy = chemotactic_term(
            cfg, P_exact.detach().repeat(repeats), grad_P.detach().repeat(repeats, 1),
            x.repeat(repeats, 1), t.repeat(repeats), exact_density_fn, cfg.n_pairs)
        noise = G_noisy.reshape(repeats, -1).std(0).max().item() / scale
    report("(ii)  Monte Carlo G(P*) against the closed form", error2, 2e-2)
    print(f"    relative spread of the estimate with {cfg.n_pairs} pairs: {noise:.2f}")

    # (iii) the exact chemical solves mu c* - Lap c* = P0 (Laplacian by automatic differentiation, float64)
    xc = x.detach().double().requires_grad_(True)
    r2 = (xc * xc).sum(-1)
    c = torch.exp(problem.log_factor.unsqueeze(0) - a * r2.unsqueeze(1) * problem.tau.unsqueeze(0))
    c = (c * problem.tau_weights).sum(1) / (4 * a)
    grad_c = torch.autograd.grad(c.sum(), xc, create_graph=True)[0]
    lap_c = 0
    for j in range(cfg.dim):
        # d/dx_j of the j-th derivative of c
        second = torch.autograd.grad(grad_c[:, j].sum(), xc, retain_graph=True)[0]
        lap_c = lap_c + second[:, j]
    error3 = (cfg.mu * c - lap_c - torch.exp(-a * r2)).abs().max().item()
    report("(iii) exact chemical: mu c* - Lap c* = P0", error3, 1e-8)

    # (iv) closed form of (-Lap)^gamma P0 against Monte Carlo
    error4 = check_fraclap(cfg, x)
    report("(iv)  (-Lap)^gamma P0, closed form against Monte Carlo", error4, 3e-2)

    # (v) exact SOE modes against int_0^t exp(-s(t-tau)) tau^beta dtau = t^(1+beta)/(1+beta) 1F1(1; 2+beta; -st)
    tq = np.array([0.003, 0.05, 0.2, 0.45])
    s = cfg.rates.double().cpu().numpy()
    st = np.outer(tq, s)               # st[k, i] = t_k s_i
    tq_column = tq.reshape(-1, 1)      # t_k as a column
    E_closed = -np.expm1(-st) / s
    E_closed = E_closed + cfg_eps * tq_column ** (1 + beta) / (1 + beta) * hyp1f1(1.0, 2.0 + beta, -st)
    E_torch = problem.soe_time_factor(torch.tensor(tq, dtype=torch.float64, device=cfg.device))
    E_code = E_torch.double().cpu().numpy()
    error5 = float(np.max(np.abs(E_code - E_closed) / np.abs(E_closed)))
    report("(v)   exact SOE modes against the 1F1 closed form", error5, 1e-6)

    if error1 >= 1e-5 or error3 >= 1e-8 or error2 >= 2e-2 or error4 >= 3e-2 or error5 >= 1e-6:
        raise RuntimeError("a check before training failed")


def check_benchmark(cfg, problem):
    # (i) Kanter's sampler: E exp(-lam X) = exp(-lam^rho)
    generator = torch.Generator(device=cfg.device)
    generator.manual_seed(7)
    orders = [cfg.alpha]
    if not cfg.classical:
        orders.append(cfg.gamma)
    worst = 0.0
    for rho in orders:
        X = problem.kanter(rho, 2000000, generator)
        for lam in (0.5, 1.0, 2.0):
            worst = max(worst, abs(torch.exp(-lam * X).mean().item() - math.exp(-lam ** rho)))
    report("(i)   Kanter's sampler: Laplace transform", worst, 3e-3)

    # (ii) the exact P(T, 0) with two independent sample sets
    x0 = torch.zeros(1, cfg.dim, device=cfg.device, dtype=torch.float64)
    tT = torch.full((1,), cfg.T, device=cfg.device, dtype=torch.float64)
    p1 = problem.density_from_samples(tT, x0, problem.sample_U(cfg.n_u_ref, 11)).item()
    p2 = problem.density_from_samples(tT, x0, problem.sample_U(cfg.n_u_ref, 12)).item()
    difference = abs(p1 - p2) / p1
    print(f"  (ii)  exact P(T,0) with two sample sets: {p1:.5f}, {p2:.5f} (difference {difference:.1e})")

    # (iii) closed form of (-Lap)^gamma P0 against Monte Carlo
    x = test_points(cfg)
    error3 = check_fraclap(cfg, x)
    report("(iii) (-Lap)^gamma P0, closed form against Monte Carlo", error3, 3e-2)

    if worst >= 3e-3 or error3 >= 3e-2:
        raise RuntimeError("a check before training failed")


# end value (2.29) with the exact solution, printed before training
def oracle_residual(cfg, problem, n_paths):
    paths = sample_paths(cfg, n_paths, cfg.n_steps)
    X = paths.X
    n_steps = X.shape[0] - 1
    n = X.shape[1]
    h = cfg.T / n_steps
    shape = (n_steps + 1, n)
    t_all = paths.times.unsqueeze(1).expand(n_steps + 1, n).reshape(-1)
    x_all = X.reshape(-1, cfg.dim)

    with torch.no_grad():
        phi = problem.exact_modes(t_all, x_all).reshape(n_steps + 1, n, cfg.n_modes)
        P0 = initial_density(cfg, x_all).reshape(shape)
        chi = problem.exact_chi(t_all, x_all).reshape(shape)
        source = problem.integrated_source(t_all, x_all).reshape(shape)
        Q_ns = driver(cfg, P0, phi, chi, source)

        t_next = paths.times[1:].unsqueeze(1).expand(n_steps, n).reshape(-1)
        phi_next = problem.exact_modes(t_next, X[:-1].reshape(-1, cfg.dim))
        phi_next = phi_next.reshape(n_steps, n, cfg.n_modes)
        stiff = (cfg.weights_stiff * (phi[:-1] - phi_next)).sum(-1)

        M = problem.exact_memory_far_field(t_all, x_all).reshape(shape)
        grad_M = problem.exact_grad_memory(t_all, x_all).reshape(n_steps + 1, n, cfg.dim)
        M_left = M[:-1]
        t_left = paths.times[:-1].unsqueeze(1).expand(n_steps, n)
        brownian = cfg.sigma_r * (grad_M[:-1] * paths.dW).sum(-1)
        if cfg.classical:
            jump = torch.zeros_like(M_left)
            compensator = torch.zeros_like(M_left)
        else:
            jump = realized_jumps(
                cfg, problem.exact_memory_far_field, X, paths.times, paths.dW, paths.jumps,
                paths.n_jumps, h)
            zeta = sample_big_jumps(cfg, (n_steps, n, cfg.n_comp))
            t_comp = t_left.unsqueeze(-1).expand(n_steps, n, cfg.n_comp).reshape(-1)
            x_comp = (X[:-1].unsqueeze(2) + zeta).reshape(-1, cfg.dim)
            M_comp = problem.exact_memory_far_field(t_comp, x_comp).reshape(n_steps, n, cfg.n_comp)
            compensator = h * cfg.lam * (M_comp - M_left.unsqueeze(-1)).mean(-1)

        start = paths.start_step
        end = paths.end_step
        span = (end - start).clamp(min=1)
        offset = (torch.rand(n, device=cfg.device) * span.float()).long()
        k0 = start + torch.minimum(offset, span - 1)
        k = torch.arange(n_steps, device=cfg.device).unsqueeze(1)
        in_sum = torch.logical_and(k >= k0.unsqueeze(0), k < end.unsqueeze(0)).float()
        # M_k0[j] = M[k0[j], j]
        path = torch.arange(n, device=cfg.device)
        M_k0 = M[k0, path]
        Y_end = M_k0 - h * (Q_ns * in_sum).sum(0) - (stiff * in_sum).sum(0)
        Y_end = Y_end + ((brownian + jump - compensator) * in_sum).sum(0)
        std_err = Y_end.std().item() / math.sqrt(n)
        mean_end = Y_end.mean().item()
        mean_square = (Y_end ** 2).mean().item()
        print(f"  ORACLE: mean end value {mean_end:+.2e} +- {std_err:.1e} (time step, SOE cut-off),"
              f" mean square {mean_square:.3e}")
