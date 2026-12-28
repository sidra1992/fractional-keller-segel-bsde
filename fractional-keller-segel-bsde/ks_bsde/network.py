# Network with the time gates (2.28), Sec. 2.4
#   phi_i = P0 (1 - exp(-s_i t)) / s_i + t^(1+alpha) / (1 + s_i t) N_i,   chi = t N_{N+1}
#   M = sum_i w_i phi_i,   P = sum_i w_i (d/dt phi_i + s_i phi_i) / sum_i w_i
import numpy as np
import torch
import torch.nn as nn

from .gaussian import initial_density
from .paths import inside_far_field


# (t, x) -> (phi_1, ..., phi_N, chi)
class ModeNetwork(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        width = cfg.width
        # input (t, x), n_hidden tanh layers, output (phi_1, ..., phi_N, chi)
        self.layers = nn.Sequential()
        self.layers.append(nn.Linear(cfg.dim + 1, width))
        self.layers.append(nn.Tanh())
        for i in range(cfg.n_hidden - 1):
            self.layers.append(nn.Linear(width, width))
            self.layers.append(nn.Tanh())
        self.layers.append(nn.Linear(width, cfg.n_modes + 1))
        # output layer: zero bias, small weights (std 1e-3)
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.layers[-1].weight, std=1e-3)

    def forward(self, t, x):
        cfg = self.cfg
        n_modes = cfg.n_modes
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        raw = self.layers(torch.cat([t, x], -1))

        s = cfg.rates.unsqueeze(0)
        t_pos = t.clamp(min=0)
        # mode of P = P0:  (1 - exp(-s t)) / s
        mode_P0 = -torch.expm1(-s * t) / s
        # t^alpha, smoothed at t = 0
        t_alpha = (t_pos + cfg.time_eps) ** cfg.alpha - cfg.time_eps ** cfg.alpha
        phi = initial_density(cfg, x).unsqueeze(-1) * mode_P0 + t * t_alpha / (1 + s * t) * raw[:, :n_modes]
        chi = t * raw[:, n_modes:]
        return torch.cat([phi, chi], -1)


# fields at a batch of n points (t, x)
class Fields:
    def __init__(self, modes, memory, chi, dmodes_dt, dchi_dt, density, grad_density, grad_memory, t, x):
        self.modes = modes                # phi_i, shape (n, N)
        self.memory = memory              # M
        self.chi = chi
        self.dmodes_dt = dmodes_dt        # d/dt phi_i, shape (n, N)
        self.dchi_dt = dchi_dt
        self.density = density            # P
        self.grad_density = grad_density  # grad_x P, shape (n, d)
        self.grad_memory = grad_memory    # grad_x M, shape (n, d)
        self.t = t
        self.x = x


# time derivative of each output
def time_derivative(out, t):
    v = torch.zeros_like(out, requires_grad=True)
    g = torch.autograd.grad(out, t, grad_outputs=v, create_graph=True)[0]
    d_out = torch.autograd.grad(g, v, grad_outputs=torch.ones_like(g), create_graph=True)[0]
    return d_out


# phi_i, chi, M, P and their derivatives at the points (t, x)
def evaluate(cfg, net, t, x):
    n_modes = cfg.n_modes
    t = t.detach().clone().requires_grad_(True)
    x = x.detach().clone().requires_grad_(True)
    out = net(t, x)
    phi = out[:, :n_modes]
    chi = out[:, n_modes]
    memory = (cfg.weights * phi).sum(-1)

    d_out = time_derivative(out, t)
    dphi_dt = d_out[:, :n_modes]
    dchi_dt = d_out[:, n_modes]
    density = (cfg.weights * (dphi_dt + cfg.rates * phi)).sum(-1) / cfg.weight_sum

    grad_density = torch.autograd.grad(density.sum(), x, create_graph=True)[0]
    grad_memory = torch.autograd.grad(memory.sum(), x, create_graph=True)[0]
    return Fields(phi, memory, chi, dphi_dt, dchi_dt, density, grad_density, grad_memory, t, x)


def density_and_grad(cfg, net, t, x, keep_graph=True):
    n_modes = cfg.n_modes
    t = t.detach().clone().requires_grad_(True)
    x = x.detach().clone().requires_grad_(True)
    phi = net(t, x)[:, :n_modes]
    dphi_dt = time_derivative(phi, t)
    P = (cfg.weights * (dphi_dt + cfg.rates * phi)).sum(-1) / cfg.weight_sum
    grad_P = torch.autograd.grad(P.sum(), x, create_graph=keep_graph)[0]
    return P, grad_P


# M(t, x) for |x| < RF, 0 outside (u_F of Sec. 2.4)
def memory_far_field(cfg, net, t, x):
    M = (cfg.weights * net(t, x)[:, :cfg.n_modes]).sum(-1)
    return torch.where(inside_far_field(cfg, x), M, torch.zeros_like(M))


# M and P of the network as functions of (t, x) only

# M(t, x)
class MemoryFunction:
    def __init__(self, cfg, net):
        self.cfg = cfg
        self.net = net

    def __call__(self, t, x):
        return memory_far_field(self.cfg, self.net, t, x)


# P(t, x) and grad P(t, x)
class DensityFunction:
    def __init__(self, cfg, net):
        self.cfg = cfg
        self.net = net

    def __call__(self, t, x):
        P, grad_P = density_and_grad(self.cfg, self.net, t, x, keep_graph=False)
        return P.detach(), grad_P.detach()


# P(t, x) at many points
def density_only(cfg, net, t, x, chunk=4096):
    out = []
    for i in range(0, x.shape[0], chunk):
        fields = evaluate(cfg, net, t[i:i + chunk], x[i:i + chunk])
        out.append(fields.density.detach().cpu().numpy())
    return np.concatenate(out)
