# Chemotactic term G(P) = kappa (grad c . grad P + P (mu c - P)), Sec. 2.4
# c and grad c are Monte Carlo averages over random-walk points x + sqrt(2S) Z, as in (2.31);
# G(P) is then computed as in (2.32).
import torch


# random-walk points x + sqrt(2S) Z and x - sqrt(2S) Z, for n_pairs pairs per point x
def random_walk_points(cfg, x, n_pairs):
    n = x.shape[0]
    Z = torch.randn(n, n_pairs, cfg.dim, device=x.device, dtype=x.dtype)
    S = -torch.log(torch.rand(n, n_pairs, 1, device=x.device, dtype=x.dtype).clamp(min=1e-12)) / cfg.mu
    shift = torch.sqrt(2.0 * S) * Z
    y = torch.cat([x.unsqueeze(1) + shift, x.unsqueeze(1) - shift], 1)
    return y.reshape(-1, cfg.dim)


# estimate (2.32) of G(P) at (t, x); density_fn(t, y) gives P and grad P at the random-walk points
def chemotactic_term(cfg, P, grad_P, x, t, density_fn, n_pairs):
    n = x.shape[0]
    y = random_walk_points(cfg, x, n_pairs)
    t_y = t.reshape(-1, 1).expand(n, 2 * n_pairs).reshape(-1)
    P_y, grad_P_y = density_fn(t_y, y)
    c = P_y.reshape(n, 2 * n_pairs).mean(1) / cfg.mu
    grad_c = grad_P_y.reshape(n, 2 * n_pairs, cfg.dim).mean(1) / cfg.mu
    return cfg.kappa * ((grad_c * grad_P).sum(-1) + P * (cfg.mu * c - P))
