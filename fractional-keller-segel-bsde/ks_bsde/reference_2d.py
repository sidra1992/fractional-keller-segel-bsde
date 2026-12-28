# Reference solution in d = 2, equation without source (Sec. 3.3)
#   P(t) = P0 - I^alpha[(-Lap)^gamma P](t) - I_t[div(kappa P grad c)](t),  mu c - Lap c = P,  P0 = exp(-a|x|^2)
# Fourier method on [-L, L)^2, graded time grid, predictor-corrector
import math

import numpy as np


class SpectralSolver2D:
    def __init__(self, N=128, L=32.0, alpha=0.4, gamma=0.75, kappa=0.5,
            mu=1.0, a=0.25, T=0.5, Nt=400):
        self.N = N
        self.L = L
        self.alpha = alpha
        self.gamma = gamma
        self.kappa = kappa
        self.mu = mu
        self.a = a
        self.T = T
        self.dx = 2.0 * L / N
        self.x = -L + 2.0 * L * np.arange(N) / N
        X1, X2 = np.meshgrid(self.x, self.x, indexing="ij")
        self.R2 = X1 ** 2 + X2 ** 2

        # wave numbers and Fourier symbols
        k = np.fft.fftfreq(N, d=self.dx) * 2.0 * np.pi
        k_half = np.fft.rfftfreq(N, d=self.dx) * 2.0 * np.pi
        self.K1, self.K2 = np.meshgrid(k, k_half, indexing="ij")
        k_squared = self.K1 ** 2 + self.K2 ** 2
        self.symbol_fraclap = k_squared ** gamma               # (-Lap)^gamma
        self.symbol_resolvent = 1.0 / (self.mu + k_squared)    # (mu - Lap)^(-1)
        # 2/3 rule
        k_max = np.abs(k).max()
        self.dealias = np.logical_and(np.abs(self.K1) < 2.0 / 3.0 * k_max, np.abs(self.K2) < 2.0 / 3.0 * k_max)

        self.set_time_grid(T * (np.arange(Nt + 1) / Nt) ** (1.0 / alpha))

    def set_time_grid(self, t):
        self.t = np.asarray(t, dtype=float)
        self.Nt = self.t.size - 1
        self.A = self.integration_weights(self.alpha)    # I^alpha
        self.B = self.integration_weights(1.0)           # I_t

    # add the output times to the grid
    def add_times(self, times):
        times = np.asarray(times, dtype=float)
        all_times = np.unique(np.concatenate([self.t, times]))
        self.set_time_grid(all_times)
        return self

    # weights W of I^beta: I^beta g(t_n) = sum_j W[n, j] g(t_j)
    def integration_weights(self, beta):
        t = self.t
        Nt = self.Nt
        W = np.zeros((Nt + 1, Nt + 1))
        gamma_beta = math.gamma(beta)
        for n in range(1, Nt + 1):
            tn = t[n]
            tj = t[:n]
            tj1 = t[1:n + 1]
            h = tj1 - tj
            p0 = ((tn - tj) ** beta - (tn - tj1) ** beta) / beta
            p1 = (tn - tj) * p0 - ((tn - tj) ** (beta + 1.0) - (tn - tj1) ** (beta + 1.0)) / (beta + 1.0)
            W[n, :n] += (h * p0 - p1) / h / gamma_beta
            W[n, 1:n + 1] += p1 / h / gamma_beta
        return W

    def fft(self, u):
        return np.fft.rfft2(u)

    def ifft(self, u_hat):
        return np.fft.irfft2(u_hat, s=(self.N, self.N))

    # div(kappa P grad c) in Fourier space
    def chemotaxis_hat(self, P_hat):
        if self.kappa == 0.0:
            return np.zeros_like(P_hat)
        P_hat = P_hat * self.dealias
        c_hat = P_hat * self.symbol_resolvent
        P = self.ifft(P_hat)
        grad_c1 = self.ifft(1j * self.K1 * c_hat)
        grad_c2 = self.ifft(1j * self.K2 * c_hat)
        flux1 = self.fft(self.kappa * P * grad_c1)
        flux2 = self.fft(self.kappa * P * grad_c2)
        return (1j * self.K1 * flux1 + 1j * self.K2 * flux2) * self.dealias

    # time stepping; returns P_hat at the save times
    def solve(self, save_times=(), iters=2):
        Nt = self.Nt
        A = self.A
        B = self.B
        lam = self.symbol_fraclap
        n1 = lam.shape[0]
        n2 = lam.shape[1]
        P_hat = np.zeros((Nt + 1, n1, n2), dtype=complex)    # all past steps
        G_hat = np.zeros_like(P_hat)                         # chemotactic term
        P_hat[0] = self.fft(np.exp(-self.a * self.R2))
        G_hat[0] = self.chemotaxis_hat(P_hat[0])

        save_index = {}
        for s in save_times:
            save_index[int(np.argmin(np.abs(self.t - s)))] = float(s)
        out = {}
        if 0 in save_index:
            out[save_index[0]] = P_hat[0].copy()

        for n in range(1, Nt + 1):
            # sums over the past steps j < n
            past_P = P_hat[:n].reshape(n, n1 * n2)
            past_G = G_hat[:n].reshape(n, n1 * n2)
            memory_P = np.matmul(A[n, :n], past_P).reshape(n1, n2)
            memory_G = np.matmul(B[n, :n], past_G).reshape(n1, n2)
            rhs = P_hat[0] - lam * memory_P - memory_G
            denom = 1.0 + lam * A[n, n]                          # implicit diffusion
            # predictor: linear extrapolation
            if n == 1:
                G_pred = G_hat[0]
            else:
                r = (self.t[n] - self.t[n - 1]) / (self.t[n - 1] - self.t[n - 2])
                G_pred = G_hat[n - 1] + (G_hat[n - 1] - G_hat[n - 2]) * r
            # corrector
            for corrector in range(iters + 1):
                P_hat[n] = (rhs - B[n, n] * G_pred) / denom
                G_pred = self.chemotaxis_hat(P_hat[n])
            G_hat[n] = G_pred
            if n in save_index:
                out[save_index[n]] = P_hat[n].copy()
        return out


# exp(2 pi i m (x + L) / (2L)) for all m
def phase(solver, x):
    L = solver.L
    m = np.fft.fftfreq(solver.N, d=1.0 / solver.N)
    return np.exp(2j * np.pi * m * (x + L) / (2.0 * L))


# P on the line x2 = 0, from the Fourier series
def reference_on_line(solver, P_hat, xs):
    P = solver.ifft(P_hat)
    coeff = np.fft.fft(P[:, solver.N // 2]) / solver.N      # column N/2 is x2 = 0
    values = np.zeros(len(xs))
    for i in range(len(xs)):
        values[i] = np.sum(coeff * phase(solver, xs[i])).real
    return values


# P on the grid xs x xs, from the Fourier series
def reference_on_plane(solver, P_hat, xs):
    C = np.fft.fft2(solver.ifft(P_hat)) / solver.N ** 2
    phases = []
    for x in xs:
        phases.append(phase(solver, x))
    values = np.zeros((len(xs), len(xs)))
    for i in range(len(xs)):
        for j in range(len(xs)):
            values[i, j] = np.sum(C * np.outer(phases[i], phases[j])).real
    return values


# solve with Nt graded steps plus the output times
def run_reference(Nt, N=128, L=32.0, alpha=0.4, gamma=0.75, kappa=0.5,
        mu=1.0, a=0.25, T=0.5, times=(), iters=2):
    solver = SpectralSolver2D(
        N=N, L=L, alpha=alpha, gamma=gamma, kappa=kappa, mu=mu, a=a, T=T, Nt=Nt)
    solver.add_times(times)
    snapshots = solver.solve(save_times=times, iters=iters)
    return solver, snapshots
