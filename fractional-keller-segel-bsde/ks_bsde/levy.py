# Levy-Ito split (Sec. 2.3, (2.18), (2.20)) and Monte Carlo estimate of (-Lap)^gamma
# jumps < r -> Brownian motion sigma_r; jumps >= r -> compound Poisson, rate lambda, law pi_r
import math

import torch


# sigma_r, lambda, jump-length cap 2 RF, N_max
def split_constants(c_jump, gamma, gamma_ratio, dim, r, classical, RF, T, n_steps):
    if classical:
        # gamma = 1: Brownian motion only
        sigma_r = math.sqrt(2.0 * c_jump)
        lam = 0.0
    else:
        # C_{d,gamma} |S^{d-1}| = 2 4^gamma Gamma(d/2 + gamma) / (Gamma(d/2) |Gamma(-gamma)|)
        sphere_const = 2.0 * 4 ** gamma * gamma_ratio / abs(math.gamma(-gamma))
        sigma_r = math.sqrt(c_jump * sphere_const * r ** (2 - 2 * gamma) / ((2 - 2 * gamma) * dim))
        lam = c_jump * sphere_const * r ** (-2 * gamma) / (2 * gamma)

    # a jump longer than 2 RF leaves |x| < RF from any point
    max_jump = 2.0 * RF

    # smallest N_max with P(N_k > N_max) < 1e-7, N_k ~ Poisson(lambda h)
    mean_jumps = lam * T / n_steps
    jump_cap = 1
    while True:
        prob_le = 0
        for j in range(jump_cap + 1):
            prob_le = prob_le + math.exp(-mean_jumps) * mean_jumps ** j / math.factorial(j)
        if 1.0 - prob_le <= 1e-7:
            break
        jump_cap += 1
    return sigma_r, lam, max_jump, jump_cap


# C_{d,gamma} |S^{d-1}| / 2 = 4^gamma Gamma(d/2 + gamma) / (Gamma(d/2) |Gamma(-gamma)|)
def fraclap_constant(gamma, gamma_ratio, classical):
    if classical:
        return None
    return 4 ** gamma * gamma_ratio / abs(math.gamma(-gamma))


# zeta ~ pi_r: length r U^(-1/(2 gamma)) (capped at 2 RF), direction g/|g|
# shape, e.g. (n1, n2) or (n1, n2, n3): returns that many jumps in R^d, size shape + (d,)
def sample_big_jumps(cfg, shape):
    size = list(shape)
    size.append(cfg.dim)
    direction = torch.randn(size, device=cfg.device)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    u = torch.rand(list(shape), device=cfg.device).clamp(min=1e-12)
    length = (cfg.r_split * u ** (-1 / (2 * cfg.gamma))).clamp(max=cfg.max_jump)
    return length.unsqueeze(-1) * direction


# gamma = 1: -Lap func(x) by autograd, sum of the second derivatives d^2 func / dx_i^2
def neg_laplacian_autograd(cfg, func, x):
    # gradients are needed here also when the caller runs under torch.no_grad()
    with torch.enable_grad():
        xx = x.detach().clone().unsqueeze(0).requires_grad_(True)
        first = torch.autograd.grad(func(xx).sum(), xx, create_graph=True)
        grad = first[0][0]
        lap = 0
        for i in range(cfg.dim):
            second = torch.autograd.grad(grad[i], xx, retain_graph=True)
            lap = lap + second[0][0, i]
    return -lap.detach()


# D(rho) = 2 func(x) - func(x + rho theta) - func(x - rho theta)
def second_difference(func, x, centre, theta, rho):
    z = rho.unsqueeze(-1) * theta
    return 2 * centre - func(x + z) - func(x - z)


# (-Lap)^gamma func at one point x by Monte Carlo, form (2.14):
#   C [E(D(rho1) / rho1^2) / (2 - 2 gamma) + E(D(rho2)) / (2 gamma)],  rho1 in (0, 1), rho2 in (1, inf)
#   D(rho) = 2 func(x) - func(x + rho theta) - func(x - rho theta),  theta uniform on the sphere
def fraclap_mc(cfg, func, x, n):
    if cfg.classical:
        return neg_laplacian_autograd(cfg, func, x)
    g = cfg.gamma
    theta = torch.randn(n, cfg.dim, device=cfg.device)
    theta = theta / theta.norm(dim=1, keepdim=True)
    rho1 = (torch.rand(n, device=cfg.device) ** (1 / (2 - 2 * g))).clamp(min=cfg.rho_min)
    rho2 = torch.rand(n, device=cfg.device).clamp(min=1e-12) ** (-1 / (2 * g))
    centre = func(x.unsqueeze(0))
    small = (second_difference(func, x, centre, theta, rho1) / rho1 ** 2).mean() / (2 - 2 * g)
    large = second_difference(func, x, centre, theta, rho2).mean() / (2 * g)
    return cfg.fraclap_const * (small + large)
