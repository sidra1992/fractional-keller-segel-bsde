# Errors against the reference solution, d = 2, equation without source (Sec. 3.3)
import math
import os

import numpy as np
import torch

from .paths import sample_in_ball
from .reference_2d import reference_on_line, reference_on_plane, run_reference


class ReferenceMonitor:
    N = 128           # Fourier modes per direction
    L = 32.0          # box [-L, L)^2
    NT = 400          # graded time steps
    ITERS = 2         # corrector passes

    def __init__(self, cfg):
        self.cfg = cfg
        # the 21 output times
        self.times = np.linspace(0.0, cfg.T, 21)
        print(f"\n  spectral reference: N = {self.N}, box [-{self.L:g}, {self.L:g})^2, {self.NT} time steps", flush=True)
        self.solver, self.snapshots = run_reference(
            self.NT, N=self.N, L=self.L, alpha=cfg.alpha, gamma=cfg.gamma,
            kappa=cfg.kappa, mu=cfg.mu, a=cfg.a, T=cfg.T, times=self.times,
            iters=self.ITERS)

        # P_ref(t_i, r) for 0 <= r <= R0 (the solution is radial)
        self.table_r = np.linspace(0.0, cfg.R0, 1201)
        rows = []
        for t in self.times:
            rows.append(reference_on_line(self.solver, self.snapshots[float(t)], self.table_r))
        self.table = np.array(rows)
        self.P_T0 = float(self.table[-1, 0])

    # reference P at (t, x); t must be one of the 21 times
    def reference_at(self, t, x):
        T = self.cfg.T
        # index i of the time t = T i / 20
        t_np = t.detach().cpu().numpy()
        index = np.rint(t_np / T * (len(self.times) - 1)).astype(int)
        r = x.detach().norm(dim=-1).cpu().numpy()
        out = np.empty_like(r)
        for i in np.unique(index):
            m = index == i
            out[m] = np.interp(r[m], self.table_r, self.table[i])
        return torch.tensor(out, dtype=x.dtype, device=x.device)

    # relative L2 error at random t and x (printed during training)
    def global_error(self, density_fn, n_samples):
        cfg = self.cfg
        i = torch.randint(0, len(self.times), (n_samples,), device=cfg.device)
        all_times = torch.tensor(self.times, dtype=torch.float32, device=cfg.device)
        t = all_times[i]
        x = sample_in_ball(cfg, n_samples, cfg.R0)
        P = density_fn(t, x)
        exact = self.reference_at(t, x)
        return (torch.norm(P - exact) / torch.norm(exact)).item()

    # e_(T,0) and e_L2 of Table 3, saved to *_vs_reference.npz
    def compare_and_save(self, save_path, times, s, profiles, grid, plane_T, method="bsde"):
        cfg = self.cfg
        T = cfg.T
        r = s.cpu().numpy().astype(float)
        P_net = np.array(profiles, dtype=float)
        grid = grid.cpu().numpy().astype(float)
        plane_net = np.array(plane_T, dtype=float)
        rows = []
        for t in times:
            rows.append(reference_on_line(self.solver, self.snapshots[float(t)], r))
        P_ref = np.array(rows)

        # e_(T,0), and e_L2 over t in [0, T] and 0 <= x1 <= R0
        value = P_net[-1, 0]
        value_ref = P_ref[-1, 0]
        error_T0 = abs(value - value_ref) / abs(value_ref)
        num = np.trapezoid(np.trapezoid((P_net - P_ref) ** 2, r, axis=1), times)
        den = np.trapezoid(np.trapezoid(P_ref ** 2, r, axis=1), times)
        error_l2 = float(math.sqrt(num / den))
        print("")
        print(f"  against the spectral reference: P(T,0) = {value:.6f}, reference {value_ref:.6f},"
              f" e_(T,0) = {error_T0:.3e}, e_L2 = {error_l2:.3e}")

        plane_ref = reference_on_plane(self.solver, self.snapshots[float(T)], grid)
        path = save_path.replace(".npz", "_vs_reference.npz")
        fields = {
            "t": times,
            "r": r,
            "P_ref": P_ref,
            "grid_s": grid,
            "grid_ref_T": plane_ref,
            "err_global_l2": error_l2,
        }
        # P_bsde for ours, P_pinn for MC-fPINN
        fields["P_" + method] = P_net
        fields["grid_" + method + "_T"] = plane_net
        # np.savez(path, **fields) saves every entry of the dictionary under its name
        np.savez(path, **fields)
        print(f"  saved -> {os.path.abspath(path)}")
        return path
