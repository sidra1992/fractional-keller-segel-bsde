# Reference solution in d = 1, equation without source (Sec. 3.3)
#   P(t) = P0 - I^alpha[(-Lap)^gamma P](t) - I_t[(kappa P c')'](t),  mu c - c'' = P,  P0 = exp(-a x^2)
# Fourier method on [-L, L), graded time grid, predictor-corrector
import math

import numpy as np


class SpectralSolver1D:
    def __init__(self, N=512, L=32.0, alpha=0.4, gamma=0.75, kappa=0.5,
            mu=1.0, a=0.5, T=0.5, Nt=400):
        self.N = N
        self.L = L
        self.alpha = alpha
        self.gamma = gamma
        self.kappa = kappa
        self.mu = mu
        self.a = a
        self.T = T
        self.dx = 2.0 * L / N
        self.x = -L + self.dx * np.arange(N)

        # wave numbers and Fourier symbols
        self.k = np.fft.rfftfreq(N, d=self.dx) * 2.0 * np.pi
        self.symbol_fraclap = np.abs(self.k) ** (2.0 * gamma)          # (-Lap)^gamma
        self.symbol_resolvent = 1.0 / (mu + self.k ** 2)               # (mu - Lap)^(-1)
        self.dealias = np.abs(self.k) < 2.0 / 3.0 * np.abs(self.k).max()   # 2/3 rule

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
        return np.fft.rfft(u)

    def ifft(self, u_hat):
        return np.fft.irfft(u_hat, n=self.N)

    # (kappa P c')' in Fourier space
    def chemotaxis_hat(self, P_hat):
        if self.kappa == 0.0:
            return np.zeros_like(P_hat)
        P_hat = P_hat * self.dealias
        P = self.ifft(P_hat)
        grad_c = self.ifft(1j * self.k * P_hat * self.symbol_resolvent)
        return 1j * self.k * self.fft(self.kappa * P * grad_c) * self.dealias

    # time stepping; returns P_hat at the save times
    def solve(self, save_times=(), iters=2):
        Nt = self.Nt
        A = self.A
        B = self.B
        lam = self.symbol_fraclap
        P_hat = np.zeros((Nt + 1, lam.size), dtype=complex)      # all past steps
        G_hat = np.zeros_like(P_hat)                             # chemotactic term
        P_hat[0] = self.fft(np.exp(-self.a * self.x ** 2))
        G_hat[0] = self.chemotaxis_hat(P_hat[0])

        save_index = {}
        for s in save_times:
            save_index[int(np.argmin(np.abs(self.t - s)))] = float(s)
        out = {}
        if 0 in save_index:
            out[save_index[0]] = P_hat[0].copy()

        for n in range(1, Nt + 1):
            # sums over the past steps j < n
            memory_P = np.matmul(A[n, :n], P_hat[:n])
            memory_G = np.matmul(B[n, :n], G_hat[:n])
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


# P at the points xs, from the Fourier series
def reference_at(solver, P_hat, xs):
    L = solver.L
    coeff = np.fft.fft(solver.ifft(P_hat)) / solver.N
    m = np.fft.fftfreq(solver.N, d=1.0 / solver.N)
    values = np.zeros(len(xs))
    for i in range(len(xs)):
        phase = np.exp(2j * np.pi * m * (xs[i] + L) / (2.0 * L))
        values[i] = np.sum(coeff * phase).real
    return values


# solve with Nt graded steps plus the output times
def run_reference(Nt, times, iters=2, N=512, L=32.0, alpha=0.4, gamma=0.75,
        kappa=0.5, mu=1.0, a=0.5, T=0.5):
    solver = SpectralSolver1D(
        N=N, L=L, alpha=alpha, gamma=gamma, kappa=kappa, mu=mu, a=a, T=T, Nt=Nt)
    solver.add_times(times)
    snapshots = solver.solve(save_times=times, iters=iters)
    return solver, snapshots
