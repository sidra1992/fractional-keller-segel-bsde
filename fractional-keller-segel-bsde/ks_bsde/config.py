# Settings of one run (Sec. 3.1) and derived constants
import math

import numpy as np
import torch

from .levy import split_constants, fraclap_constant
from .soe import soe


class Config:
    def __init__(self, dim=100, test="smooth", alpha=0.4, gamma=0.75, kappa=0.5, delta=1e-2,
            steps=50000, nq=64, seed=42, outdir="new_results", script="keller_segel"):
        # options of the run scripts
        self.dim = dim
        self.test = test              # "smooth", "singular", "free" (None for the benchmark)
        self.alpha = alpha            # order of the time derivative
        self.gamma = gamma            # order of the fractional Laplacian; gamma = 1 is the Laplacian
        self.kappa = kappa            # chemotactic sensitivity
        self.delta = delta            # cut-off of the SOE approximation
        self.steps = steps
        self.nq = nq                  # Gauss-Legendre nodes for the exact chemical of the tests
        self.seed = seed
        self.outdir = outdir
        self.script = script          # "keller_segel", "d2_reference", "benchmark"

        # equation and test problems
        self.T = 0.5
        self.mu = 1.0                 # decay rate of the chemical
        self.test_eps = 0.5           # vartheta of the manufactured solutions P* = (1 + vartheta t^beta) P0
        self.a = 1.0 / (2 * dim)      # P0(x) = exp(-a |x|^2)

        # sum-of-exponentials approximation
        self.soe_tol = 1e-3           # tolerance eps of the SOE approximation
        self.slow_cut = 1.0           # mode i is slow if s_i T <= slow_cut

        # paths
        self.n_paths = 512            # N_P: paths per iteration (all enter L_o)
        self.n_paths_bsde = 128       # N_b: paths per iteration that enter L_b
        self.n_steps = 100            # K: time steps
        self.frac_start_T = 0.25      # probability that a path starts at t = T
        self.r_split = 0.3            # r: radius of the Levy-Ito split
        self.n_comp = 8               # N_zeta: samples for the jump compensator

        # chemotactic term
        self.n_pairs = 4              # N_c: antithetic pairs for c and grad c
        self.n_chi = 2048             # N_chi: points per iteration for the chi equation

        # network and training
        self.width = 256
        self.n_hidden = 5
        self.time_eps = 1e-8          # t^alpha is computed as (t + eps)^alpha - eps^alpha
        self.lr0 = 5e-4               # initial learning rate (cosine decay to lr_min)
        self.lr_min = 1e-6
        self.clip = 10.0              # gradient norm clipping
        self.spike_factor = 10.0      # skip an iteration whose loss exceeds this times the running loss
        self.collapse_factor = 5.0    # roll back if the running loss exceeds this times its best value
        self.checkpoint_every = 250
        self.guard_start = 500        # the two rules above start after this many iterations
        self.max_skip = 20            # rollback after this many skips in a row

        # Monte Carlo checks and evaluation
        self.n_fraclap = 20000        # samples for (-Lap)^gamma M at (T, 0)
        self.rho_min = 0.02           # smallest radius in this Monte Carlo estimate
        self.n_mc_test = 200000       # samples in the check of (-Lap)^gamma P0 before training
        self.n_gauss_jacobi = 48      # nodes for the exact SOE modes of the singular test
        self.run_oracle = True        # print the BSDE residual of the exact solution before training
        self.oracle_paths = 256

        # benchmark only
        self.n_u_ref = 200000         # samples of the subordinator for the exact solution
        self.n_u_final = 20000000     # samples for the exact value P(T, 0)
        self.n_laguerre = 200         # Gauss-Laguerre nodes for P(T, 0) of the SOE model

        if script == "benchmark":
            self.test = None
            self.kappa = 0.0
            self.n_paths_bsde = 512
            self.run_oracle = False

        self.compute_constants()

    def compute_constants(self):
        # constants of Sec. 2.1-2.4
        T = self.T
        dim = self.dim
        self.classical = self.gamma >= 1.0
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")
        self.gamma_alpha = math.gamma(self.alpha)
        self.gamma_1_alpha = math.gamma(1 + self.alpha)
        # Gamma(d/2 + gamma) / Gamma(d/2)
        self.gamma_ratio = math.exp(math.lgamma(dim / 2 + self.gamma) - math.lgamma(dim / 2))

        # radii: errors on |x| <= R0, training paths start in |x| < 1.5 R0, far field |x| >= RF
        self.R0 = max(2.0 * math.sqrt(dim), 6.0)
        self.RF = 5.0 * self.R0
        self.R_train = 1.5 * self.R0

        # SOE weights w_i and rates s_i (Sec. 2.1, Appendix F)
        rates_np, weights_np = soe(self.alpha, self.soe_tol, self.delta, T)
        self.rates_np = rates_np
        self.weights_np = weights_np
        self.weights = torch.tensor(weights_np, dtype=torch.float32, device=self.device)
        self.rates = torch.tensor(rates_np, dtype=torch.float32, device=self.device)
        self.n_modes = len(weights_np)
        self.weight_sum = float(self.weights.sum())
        # weights varpi_i of the mode loss (2.33)
        scale = self.weights / (1 + self.rates)
        self.mode_scale = (scale / scale.max()).unsqueeze(0)
        # slow modes (the set S) and stiff modes
        self.slow = self.rates * T <= self.slow_cut
        self.weights_slow = self.weights * self.slow
        stiff = torch.logical_not(self.slow)
        self.weights_stiff = self.weights * stiff
        self.w_slow = float(self.weights_slow.sum())       # W_slow
        # the forward process has the generator -c_jump (-Lap)^gamma, c_jump = sigma^2 / 2
        self.c_jump = self.w_slow / self.gamma_alpha

        # Levy-Ito split (Sec. 2.3)
        split = split_constants(
            self.c_jump, self.gamma, self.gamma_ratio, dim, self.r_split, self.classical, self.RF, T, self.n_steps)
        self.sigma_r, self.lam, self.max_jump, self.jump_cap = split
        self.fraclap_const = fraclap_constant(self.gamma, self.gamma_ratio, self.classical)


def seed_everything(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
