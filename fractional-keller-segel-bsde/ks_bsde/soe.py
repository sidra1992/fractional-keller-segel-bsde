# Sum-of-exponentials approximation of the kernel (Sec. 2.1, Appendix F):
#   tau^(alpha-1) ~ sum_i w_i exp(-s_i tau)  for delta <= tau <= T
# The method is that of Beylkin and Monzon (2010).
import math

import numpy as np
from scipy.linalg import expm, hankel
from scipy.special import roots_genlaguerre


# Prony's method

# Prony system A q = -b, rank-revealing QR
def least_squares_qr(A, b, tol=1e-13):
    m = A.shape[0]
    Q, R = np.linalg.qr(A, mode="reduced")
    rank = int(np.sum(np.abs(np.diag(R)) > tol))
    Q_H = Q[:, :rank].conj().T
    rhs = np.matmul(Q_H, b[rank:m + rank])
    return np.linalg.solve(R[:rank, :rank], rhs)


# least squares A x = b, truncated SVD: x = sum_{i < rank} (u_i^H b / s_i) v_i
def least_squares_svd(A, b, tol=1e-12):
    U, S, Vh = np.linalg.svd(A, full_matrices=False)
    rank = int(np.sum(S > tol))
    x = np.zeros(A.shape[1], dtype=A.dtype)
    V = Vh.conj().T
    for i in range(rank):
        coefficient = np.matmul(U[:, i].conj(), b) / S[i]
        x = x + coefficient * V[:, i]
    return x


# sum_j weights_j exp(nodes_j r) -> sum with fewer terms
def prony(nodes, weights):
    M = nodes.size
    moments = np.zeros(2 * M)
    for j in range(2 * M):
        moments[j] = np.sum((nodes ** j) * weights)
    H = hankel(moments[:M], moments[M - 1:2 * M - 1])     # H[i, j] = moments[i + j]
    q = least_squares_qr(H, -moments)
    coeff = np.concatenate(([1.0 + 0j], np.flip(q)))
    new_nodes = np.roots(coeff)              # roots of the polynomial with these coefficients
    A = np.zeros((2 * M, new_nodes.size), dtype=complex)
    for j in range(2 * M):
        A[j] = new_nodes ** j
    new_weights = least_squares_svd(A, moments.astype(complex))
    keep = np.real(new_nodes) < 0
    new_nodes = new_nodes[keep]
    new_weights = new_weights[keep]
    order = np.argsort(np.real(new_nodes))
    return new_weights[order], new_nodes[order]


# SOE on [delta, T]: rates s_i and weights w_i (Appendix F)
def soe(alpha, eps, delta, T):
    beta = 1.0 - alpha
    eta = 2 * math.pi / (math.log(3.0) + beta * math.log(1.0 / math.cos(1.0)) + math.log(1.0 / eps))
    t_low = math.log(eps * math.gamma(1.0 + beta)) / beta
    t_up = math.log(T / delta) + math.log(math.log(1.0 / eps))
    t_up += math.log(beta) + 0.5
    n_minus = math.floor(t_low / eta)
    n_plus = math.ceil(t_up / eta)

    # terms with n < 0: reduced by Prony's method
    n1 = np.arange(n_minus, 0, dtype=float)
    nodes = -np.exp(eta * n1)
    weights = eta / math.gamma(beta) * np.exp(beta * eta * n1)
    weights_neg, nodes_neg = prony(nodes, weights)
    # terms with n >= 0: kept
    n2 = np.arange(0, n_plus + 1, dtype=float)
    s_hat = np.concatenate((-np.real(nodes_neg), np.exp(eta * n2)))
    w_hat = np.concatenate((np.real(weights_neg), eta / math.gamma(beta) * np.exp(beta * eta * n2)))

    # rescaling from [delta/T, 1] to [delta, T]
    return np.maximum(s_hat / T, 1e-12), w_hat / T ** beta


# sum_i w_i exp(-s_i tau)
def soe_sum(tau, s, w):
    total = np.zeros(len(tau))
    for i in range(len(s)):
        total = total + w[i] * np.exp(-s[i] * tau)
    return total


# Benchmark: P(T, 0) of the SOE model, kappa = 0, f = 0
# Fourier space with |xi|^2 = 4 a u: linear ODEs for the modes (matrix exponential),
# then P(T, 0) = E[m(T, u)], u ~ Gamma(d/2), by Gauss-Laguerre quadrature
def soe_model_P_T0(rates, weights, dim, gamma, gamma_alpha, a, T, n_laguerre=200):
    n_modes = len(weights)
    # for large d the Gauss-Laguerre weights overflow (no warning is printed; see below)
    with np.errstate(over="ignore", invalid="ignore"):
        nodes, qweights = roots_genlaguerre(n_laguerre, dim / 2 - 1)
        qweights = qweights / np.exp(math.lgamma(dim / 2))
    if not np.all(np.isfinite(qweights)):
        # then: trapezoidal rule for the Gamma(d/2) density, on the mean +- 12 standard deviations
        k = dim / 2
        sd = math.sqrt(k)
        nodes = np.linspace(max(k - 12 * sd, 1e-12), k + 12 * sd, 4001)
        density = np.exp((k - 1) * np.log(nodes) - nodes - math.lgamma(k))
        qweights = density * np.gradient(nodes)
        qweights[0] *= 0.5
        qweights[-1] *= 0.5
        qweights = qweights / qweights.sum()

    total = 0.0
    for u, qw in zip(nodes, qweights):
        lam = (4 * a * u) ** gamma
        A = -np.diag(rates) - (lam / gamma_alpha) * np.outer(np.ones(n_modes), weights)
        B = np.zeros((n_modes + 1, n_modes + 1))
        B[:n_modes, :n_modes] = A
        B[:n_modes, n_modes] = 1.0
        phi = expm(B * T)[:n_modes, n_modes]
        total += qw * (1.0 - lam / gamma_alpha * np.dot(weights, phi))
    return total
