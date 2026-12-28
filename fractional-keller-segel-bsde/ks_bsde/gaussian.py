# Initial density P0(x) = exp(-a |x|^2), a = 1/(2d), and its closed forms (Appendix E)
import torch
from scipy.special import hyp1f1


def initial_density(cfg, x):
    return torch.exp(-cfg.a * (x * x).sum(-1))


# grad P0 = -2 a x P0
def grad_initial_density(cfg, x):
    return (-2 * cfg.a * initial_density(cfg, x)).unsqueeze(-1) * x


# (-Lap)^gamma P0 = (4a)^gamma Gamma(d/2+gamma)/Gamma(d/2) 1F1(d/2+gamma; d/2; -a|x|^2)
# gamma = 1: -Lap P0 = (2ad - 4a^2|x|^2) P0
def fraclap_initial_density(cfg, x):
    if cfg.classical:
        r2 = (x * x).sum(-1)
        return ((2 * cfg.a * cfg.dim - 4 * cfg.a * cfg.a * r2) * initial_density(cfg, x)).detach()
    r2 = (x.detach() * x.detach()).sum(-1).cpu().double().numpy()
    value = (4 * cfg.a) ** cfg.gamma * cfg.gamma_ratio * hyp1f1(cfg.gamma + cfg.dim / 2, cfg.dim / 2, -cfg.a * r2)
    return torch.tensor(value, dtype=x.dtype, device=x.device)
