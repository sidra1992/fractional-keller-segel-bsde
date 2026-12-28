# Test problems of Sec. 3.3 and 3.4 (Appendix E)
import math

import numpy as np
import torch
from scipy.special import roots_jacobi

from ..gaussian import initial_density, grad_initial_density, fraclap_initial_density
from ..paths import inside_far_field


class ManufacturedProblem:
    def __init__(self, cfg, test):
        assert test in ("smooth", "singular", "free")
        self.cfg = cfg
        self.test = test
        self.free = test == "free"
        self.has_exact_chemical = not self.free
        # P* = (1 + vartheta t^beta) P0
        if test == "singular":
            self.beta = cfg.alpha
        else:
            self.beta = 1.0
        beta = self.beta
        alpha = cfg.alpha

        # I^alpha t^q = Gamma(1+q)/Gamma(1+alpha+q) t^(alpha+q)
        self.C1 = math.gamma(1 + beta) / math.gamma(1 + alpha + beta)

        # exact chemical (Gauss-Legendre)
        nodes, qweights = np.polynomial.legendre.leggauss(cfg.nq)
        self.tau = torch.tensor(0.5 * (nodes + 1), dtype=torch.float64, device=cfg.device)
        self.tau_weights = torch.tensor(0.5 * qweights, dtype=torch.float64, device=cfg.device)
        self.log_factor = -cfg.mu * (1 / self.tau - 1) / (4 * cfg.a) + (cfg.dim / 2 - 2) * torch.log(self.tau)

        # exact modes, singular test (Gauss-Jacobi)
        nodes, qweights = roots_jacobi(cfg.n_gauss_jacobi, beta, 0.0)
        self.jacobi_nodes = torch.tensor(0.5 * (nodes + 1), dtype=torch.float64, device=cfg.device)
        self.jacobi_weights = torch.tensor(qweights * 0.5 ** (beta + 1), dtype=torch.float64, device=cfg.device)

    # exact solution

    # 1 + vartheta t^beta
    def time_factor(self, t):
        return 1.0 + self.cfg.test_eps * t.clamp(min=0) ** self.beta

    def exact_density(self, t, x):
        return self.time_factor(t) * initial_density(self.cfg, x)

    # P*(T, 0)
    def exact_value_T0(self):
        if self.free:
            return float("nan")
        return 1.0 + self.cfg.test_eps * self.cfg.T ** self.beta

    # J0(r2) and J1(r2) of the exact chemical
    def chemical_integrals(self, r2):
        a = self.cfg.a
        chunk = 8192
        r = r2.detach().double().reshape(-1)
        J0 = torch.empty_like(r)
        J1 = torch.empty_like(r)
        for i in range(0, r.numel(), chunk):
            e = torch.exp(self.log_factor.unsqueeze(0) - a * r[i:i + chunk].unsqueeze(1) * self.tau.unsqueeze(0))
            e = e * self.tau_weights
            J0[i:i + chunk] = e.sum(1) / (4 * a)
            J1[i:i + chunk] = (e * self.tau).sum(1) / (4 * a)
        return J0.to(r2.dtype).reshape(r2.shape), J1.to(r2.dtype).reshape(r2.shape)

    # c* and grad c* at t = T
    def exact_chemical_T(self, x):
        cfg = self.cfg
        J0, J1 = self.chemical_integrals((x * x).sum(-1))
        factor = 1 + cfg.test_eps * cfg.T ** self.beta
        c = factor * J0
        grad_c = -2 * cfg.a * x * (factor * J1).unsqueeze(-1)
        return c, grad_c

    # G0, with G(P*) = (1 + vartheta t^beta)^2 G0
    def chemotactic_profile(self, x):
        cfg = self.cfg
        r2 = (x * x).sum(-1)
        J0, J1 = self.chemical_integrals(r2)
        P0 = initial_density(cfg, x)
        return cfg.kappa * P0 * (4.0 * cfg.a * cfg.a * r2 * J1 + cfg.mu * J0 - P0)

    # exact chi
    def exact_chi(self, t, x):
        return self.integral_time_factor_squared(t) * self.chemotactic_profile(x)

    # time integrals

    # I^alpha[1 + vartheta t^beta]
    def frac_integral_time_factor(self, t):
        cfg = self.cfg
        t_pos = t.clamp(min=0)
        t_alpha = t_pos ** cfg.alpha
        t_beta = t_pos ** self.beta
        return t_alpha / cfg.gamma_1_alpha + cfg.test_eps * self.C1 * t_alpha * t_beta

    # I_t[(1 + vartheta t^beta)^2]
    def integral_time_factor_squared(self, t):
        eps = self.cfg.test_eps
        beta = self.beta
        t_pos = t.clamp(min=0)
        t_beta = t_pos ** beta
        return (t_pos + 2.0 * eps * t_pos * t_beta / (1 + beta)
                + (eps * eps) * t_pos * t_beta * t_beta / (1 + 2 * beta))

    # I_t f (0 for the free test)
    def integrated_source(self, t, x):
        if self.free:
            return torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        return self.integrated_source_closed(t, x)

    # I_t f = P* - P0 + I^alpha[(-Lap)^gamma P*] + I_t[G(P*)]
    def integrated_source_closed(self, t, x):
        cfg = self.cfg
        P0 = initial_density(cfg, x)
        G0 = self.chemotactic_profile(x)
        t_pos = t.clamp(min=0)
        return (cfg.test_eps * t_pos ** self.beta * P0
                + self.frac_integral_time_factor(t) * fraclap_initial_density(cfg, x)
                + self.integral_time_factor_squared(t) * G0)

    # exact modes

    # int_0^t exp(-s(t-tau)) tau^beta dtau
    def jacobi_integral(self, s, t):
        beta = self.beta
        s = s.double()
        td = t.double()
        z = s * td
        # z <= 30: Gauss-Jacobi quadrature
        z_small = z.clamp(max=30.0)
        F_quad = (torch.exp(-z_small.unsqueeze(-1) * self.jacobi_nodes) * self.jacobi_weights).sum(-1)
        # z > 30: asymptotic series
        z_large = z.clamp(min=30.0)
        F_series = torch.zeros_like(z_large)
        pochhammer = torch.ones_like(z_large)
        for k in range(14):
            F_series = F_series + pochhammer / z_large ** (k + 1)
            pochhammer = pochhammer * (-beta + k)
        F = torch.where(z <= 30.0, F_quad, F_series)
        return (td ** (1 + beta) * F).to(t.dtype)

    # time factor of the exact modes
    def soe_time_factor(self, t):
        cfg = self.cfg
        s = cfg.rates.to(t.device).unsqueeze(0)
        tt = t.clamp(min=0).unsqueeze(-1)
        st = s * tt
        small = st < 1e-4
        E1 = torch.where(small, tt - s * tt * tt / 2, -torch.expm1(-st) / s)
        if self.beta == 1.0:
            E2 = torch.where(small, tt * tt / 2 - s * tt ** 3 / 6, (tt - E1) / s)
        else:
            E2 = self.jacobi_integral(s, tt)
        return E1 + cfg.test_eps * E2

    # phi_i = P0(x) E_i(t)
    def exact_modes(self, t, x):
        return initial_density(self.cfg, x).unsqueeze(-1) * self.soe_time_factor(t)

    # exact M, 0 for |x| >= RF
    def exact_memory_far_field(self, t, x):
        M = (self.cfg.weights * self.exact_modes(t, x)).sum(-1)
        return torch.where(inside_far_field(self.cfg, x), M, torch.zeros_like(M))

    # exact grad M
    def exact_grad_memory(self, t, x):
        return (self.cfg.weights * self.soe_time_factor(t)).sum(-1).unsqueeze(-1) * grad_initial_density(self.cfg, x)

    # output after training

    # P* on the profile points
    def exact_profile(self, t, x, n):
        if self.free:
            return np.full(n, np.nan, np.float32)
        return self.exact_density(t, x).cpu().numpy()

    # errors of P and chi (Table 5)
    def diagnostic_errors(self, t, x, P, chi):
        if self.free:
            return float("nan"), float("nan")
        exact = self.exact_density(t, x)
        chi_exact = self.exact_chi(t, x)
        error_P = (torch.norm(P - exact) / torch.norm(exact)).item()
        error_chi = (torch.norm(chi - chi_exact) / torch.norm(chi_exact)).item()
        return error_P, error_chi
