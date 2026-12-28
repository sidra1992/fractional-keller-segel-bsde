# MC-fPINN of Guo, Wu, Yu and Zhou (2022), the reference method of Sec. 3.3
#   R(t, x) = u - P0 + I^alpha[(-Lap)^gamma u] + I_t[G(u)] - I_t f,  G(u) = div(kappa u grad c)
# u(t, x) = P0(x) + t^alpha N(t, x); every term of R is a Monte Carlo average
# loss: mean of R1 * R2, two independent estimates of R at the same points
import torch
import torch.nn as nn

from ks_bsde.gaussian import initial_density
from ks_bsde.paths import inside_far_field


# (t, x) -> N(t, x), same layers as our network
class PINNNetwork(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.width
        self.layers = nn.Sequential()
        self.layers.append(nn.Linear(cfg.dim + 1, width))
        self.layers.append(nn.Tanh())
        for i in range(cfg.n_hidden - 1):
            self.layers.append(nn.Linear(width, width))
            self.layers.append(nn.Tanh())
        self.layers.append(nn.Linear(width, 1))
        nn.init.zeros_(self.layers[-1].bias)
        nn.init.normal_(self.layers[-1].weight, std=1e-3)

    def forward(self, t, x):
        return self.layers(torch.cat([t.unsqueeze(-1), x], -1)).squeeze(-1)


# u(t, x) = P0(x) + t^alpha N(t, x) for |x| < RF, 0 outside
class PINNModel:
    def __init__(self, cfg, net):
        self.cfg = cfg
        self.net = net

    def __call__(self, t, x):
        cfg = self.cfg
        gate = t.clamp(min=0) ** cfg.alpha
        return (initial_density(cfg, x) + gate * self.net(t, x)) * inside_far_field(cfg, x).to(x.dtype)


def value_and_grad(model, t, x, keep_graph):
    with torch.enable_grad():
        xx = x.detach().requires_grad_(True)
        u = model(t, xx)
        grad_u = torch.autograd.grad(u.sum(), xx, create_graph=keep_graph)[0]
    return u, grad_u


# -Lap u by the Hutchinson estimator, +-1 probes (gamma = 1)
def neg_laplacian_hutchinson(cfg, model, t, x, n_probes, keep_graph):
    m, d = x.shape
    with torch.enable_grad():
        xx = x.unsqueeze(1).expand(m, n_probes, d).reshape(-1, d).detach().requires_grad_(True)
        tt = t.unsqueeze(1).expand(m, n_probes).reshape(-1)
        u = model(tt, xx)
        grad_u = torch.autograd.grad(u.sum(), xx, create_graph=True)[0]
        v = 2.0 * torch.randint(0, 2, xx.shape, device=cfg.device).to(xx.dtype) - 1.0
        hess_v = torch.autograd.grad((grad_u * v).sum(), xx, create_graph=keep_graph)[0]
    return -(hess_v * v).sum(-1).reshape(m, n_probes).mean(-1)


# I^alpha[(-Lap)^gamma u](t, x); (-Lap)^gamma u by (2.14), split at radius 1
# I^alpha g(t) = t^alpha / Gamma(1+alpha) E[g(t (1 - U^(1/alpha)))]
def frac_term(cfg, model, t, x, n_time, n_space, keep_graph):
    n, d = x.shape
    U = torch.rand(n, n_time, device=cfg.device)
    tau = t.unsqueeze(1) * (1.0 - U ** (1.0 / cfg.alpha))                   # (n, n_time)
    x_rep = x.unsqueeze(1).expand(n, n_time, d).reshape(-1, d)
    if cfg.classical:
        tau_all = tau.reshape(-1)
        lap = neg_laplacian_hutchinson(cfg, model, tau_all, x_rep, n_space, keep_graph)
        lap = lap.reshape(n, n_time)
    else:
        g = cfg.gamma
        half = n_space // 2
        u_centre = model(tau.reshape(-1), x_rep).reshape(n, n_time)
        theta = torch.randn(n, n_time, n_space, d, device=cfg.device)
        theta = theta / theta.norm(dim=-1, keepdim=True)
        # half of the radii in (0, 1), half in (1, inf)
        rho_in = torch.rand(n, n_time, half, device=cfg.device) ** (1.0 / (2.0 - 2.0 * g))
        rho_in = rho_in.clamp(min=cfg.rho_min)
        rho_out = torch.rand(n, n_time, half, device=cfg.device).clamp(min=1e-12) ** (-1.0 / (2.0 * g))
        rho = torch.cat([rho_in, rho_out], -1)                              # (n, n_time, n_space)
        z = rho.unsqueeze(-1) * theta
        t_z = tau.unsqueeze(2).expand(n, n_time, n_space).reshape(-1)
        x_centre = x.unsqueeze(1).unsqueeze(2)
        u_plus = model(t_z, (x_centre + z).reshape(-1, d)).reshape(n, n_time, n_space)
        u_minus = model(t_z, (x_centre - z).reshape(-1, d)).reshape(n, n_time, n_space)
        D = 2.0 * u_centre.unsqueeze(-1) - u_plus - u_minus
        small = (D[:, :, :half] / rho[:, :, :half] ** 2).mean(-1) / (2.0 - 2.0 * g)
        large = D[:, :, half:].mean(-1) / (2.0 * g)
        lap = cfg.fraclap_const * (small + large)                          # (n, n_time)
    return t.clamp(min=0) ** cfg.alpha / cfg.gamma_1_alpha * lap.mean(-1)


# I_t[G(u)](t, x); c and grad c by (2.31)
def chemotaxis_term(cfg, model, t, x, n_time, n_pairs, keep_graph):
    n, d = x.shape
    s = (t.unsqueeze(1) * torch.rand(n, n_time, device=cfg.device)).reshape(-1)
    xs = x.unsqueeze(1).expand(n, n_time, d).reshape(-1, d)
    u_s, grad_u_s = value_and_grad(model, s, xs, keep_graph)
    m = n * n_time
    Z = torch.randn(m, n_pairs, d, device=cfg.device)
    S = -torch.log(torch.rand(m, n_pairs, 1, device=cfg.device).clamp(min=1e-12)) / cfg.mu
    shift = torch.sqrt(2.0 * S) * Z
    y = torch.cat([xs.unsqueeze(1) + shift, xs.unsqueeze(1) - shift], 1).reshape(-1, d)
    t_y = s.unsqueeze(1).expand(m, 2 * n_pairs).reshape(-1)
    u_y, grad_u_y = value_and_grad(model, t_y, y, keep_graph)
    c = u_y.reshape(m, -1).mean(1) / cfg.mu
    grad_c = grad_u_y.reshape(m, 2 * n_pairs, d).mean(1) / cfg.mu
    G = cfg.kappa * ((grad_c * grad_u_s).sum(-1) + u_s * (cfg.mu * c - u_s))
    return t * G.reshape(n, n_time).mean(-1)


# residual R(t, x)
def residual(cfg, problem, model, t, x, n_time, n_space, n_chem_time, n_pairs, keep_graph):
    u = model(t, x)
    frac = frac_term(cfg, model, t, x, n_time, n_space, keep_graph)
    if cfg.kappa != 0.0:
        chem = chemotaxis_term(cfg, model, t, x, n_chem_time, n_pairs, keep_graph)
    else:
        chem = torch.zeros_like(u)
    with torch.no_grad():
        source = problem.integrated_source(t, x)
    R = u - initial_density(cfg, x) + frac + chem - source
    return R
