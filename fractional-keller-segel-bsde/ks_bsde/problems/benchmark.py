# Benchmark of Sec. 3.2: kappa = 0, f = 0, P0(x) = exp(-a|x|^2)
# exact solution (3.2) by subordination, D and T1 one-sided stable of orders alpha and gamma,
# U = D^(-alpha/gamma) T1:
#   P(t, x) = E_U[(1 + 4a t^(alpha/gamma) U)^(-d/2) exp(-a |x|^2 / (1 + 4a t^(alpha/gamma) U))]
import math

import numpy as np
import torch

from ..soe import soe_model_P_T0


class BenchmarkProblem:
    def __init__(self, cfg):
        self.cfg = cfg
        self.free = False
        # samples of U for the exact solution during training and in the diagnostics
        self.U_samples = self.sample_U(cfg.n_u_ref, 1000)

    # one-sided stable samples of order rho, E exp(-lam X) = exp(-lam^rho) (Kanter's formula)
    def kanter(self, rho, n, generator):
        device = self.cfg.device
        u = torch.rand(n, generator=generator, dtype=torch.float64, device=device)
        u = (math.pi * u).clamp(1e-12, math.pi - 1e-12)
        w = torch.rand(n, generator=generator, dtype=torch.float64, device=device)
        w = -torch.log(w.clamp(min=1e-300))
        first = torch.sin(rho * u) / torch.sin(u) ** (1 / rho)
        second = (torch.sin((1 - rho) * u) / w) ** ((1 - rho) / rho)
        return first * second

    # U = D^(-alpha/gamma) T1
    def sample_U(self, n, seed):
        cfg = self.cfg
        generator = torch.Generator(device=cfg.device)
        generator.manual_seed(seed)
        D = self.kanter(cfg.alpha, n, generator)
        if cfg.classical:
            T1 = torch.ones_like(D)
        else:
            T1 = self.kanter(cfg.gamma, n, generator)
        return D ** (-cfg.alpha / cfg.gamma) * T1

    # P(t, x) as the average over the samples U
    def density_from_samples(self, t, x, U, chunk=2 ** 24):
        cfg = self.cfg
        td = t.detach().double().reshape(-1)
        r2 = (x.detach().double() ** 2).sum(-1).reshape(-1)
        out = torch.empty_like(td)
        batch = max(1, chunk // U.numel())
        for i in range(0, td.numel(), batch):
            t_part = td[i:i + batch].unsqueeze(1)
            r2_part = r2[i:i + batch].unsqueeze(1)
            s = 1.0 + 4 * cfg.a * t_part ** (cfg.alpha / cfg.gamma) * U.unsqueeze(0)
            out[i:i + batch] = torch.exp(-0.5 * cfg.dim * torch.log(s) - cfg.a * r2_part / s).mean(1)
        return out.to(x.dtype)

    def exact_density(self, t, x):
        return self.density_from_samples(t, x, self.U_samples)

    # exact P(T, 0) from 10 sample sets, and P(T, 0) of the SOE model (Table 2)
    def reference_values(self):
        cfg = self.cfg
        values = []
        with torch.no_grad():
            x0 = torch.zeros(1, cfg.dim, device=cfg.device, dtype=torch.float64)
            tT = torch.full((1,), cfg.T, device=cfg.device, dtype=torch.float64)
            for j in range(10):
                U = self.sample_U(cfg.n_u_final // 10, 100 + j)
                values.append(self.density_from_samples(tT, x0, U).item())
        exact = float(np.mean(values))
        soe_value = soe_model_P_T0(
            cfg.rates_np, cfg.weights_np, cfg.dim, cfg.gamma,
            cfg.gamma_alpha, cfg.a, cfg.T, cfg.n_laguerre)
        return exact, soe_value

    # I_t f = 0
    def integrated_source(self, t, x):
        return torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)

    def exact_profile(self, t, x, n):
        return self.exact_density(t, x).cpu().numpy()
