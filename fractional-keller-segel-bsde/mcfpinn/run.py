# One MC-fPINN run: setup, training, profiles, output file
import copy
import math
import os
import time

import numpy as np
import torch

from ks_bsde.config import seed_everything
from ks_bsde.paths import sample_in_ball
from ks_bsde.problems import ManufacturedProblem
from ks_bsde.reference_monitor import ReferenceMonitor
from .method import PINNNetwork, PINNModel, residual


class Samples:
    # Monte Carlo sample sizes of the residual
    def __init__(self, n_points, n_t, n_z, n_c, n_conv):
        assert n_z % 2 == 0, "N_Z must be even"
        self.n_points = n_points      # collocation points per iteration
        self.n_t = n_t                # time samples per point for I^alpha
        self.n_z = n_z                # space samples per time sample for (-Lap)^gamma
        self.n_c = n_c                # time samples per point for I_t[G]
        self.n_conv = n_conv          # antithetic pairs for the chemical


def density_at(model, t, x, chunk=8192):
    out = []
    with torch.no_grad():
        for i in range(0, x.shape[0], chunk):
            out.append(model(t[i:i + chunk], x[i:i + chunk]))
    return torch.cat(out)


# P(t, x) as a function, for the reference monitor
class ModelDensity:
    def __init__(self, model):
        self.model = model

    def __call__(self, t, x):
        return density_at(self.model, t, x)


def value_at_T0(cfg, model):
    t = torch.full((1,), cfg.T, device=cfg.device)
    x = torch.zeros(1, cfg.dim, device=cfg.device)
    return density_at(model, t, x).item()


def global_error(cfg, problem, model, monitor, n_samples=4096):
    # e_L2 of (3.1); without source: only in d = 2, against the reference
    if problem.free and monitor is None:
        return float("nan")
    if problem.free:
        density_fn = ModelDensity(model)
        return monitor.global_error(density_fn, n_samples)
    t = cfg.T * torch.rand(n_samples, device=cfg.device)
    x = sample_in_ball(cfg, n_samples, cfg.R0)
    exact = problem.exact_density(t, x)
    return (torch.norm(density_at(model, t, x) - exact) / torch.norm(exact)).item()


def x1_axis(cfg, s):
    x = torch.zeros(s.numel(), cfg.dim, device=cfg.device)
    x[:, 0] = s
    return x


def print_setup(cfg, samples):
    print("")
    print("=" * 90)
    print(f"  MC-fPINN: d = {cfg.dim}, alpha = {cfg.alpha}, gamma = {cfg.gamma}, kappa = {cfg.kappa},"
        f" T = {cfg.T}, test {cfg.test}")
    print(f"  {samples.n_points} points per iteration; I^alpha: {samples.n_t} times x {samples.n_z}"
        f" space samples; I_t G: {samples.n_c} times x {samples.n_conv} pairs")
    print("=" * 90)


# returns the training time in seconds
def train(cfg, problem, net, model, samples, P_ref, monitor):
    params = list(net.parameters())
    optimizer = torch.optim.Adam(params, lr=cfg.lr0)
    running_loss = None
    best_running_loss = float("inf")
    best_state = copy.deepcopy(net.state_dict())
    best_step = 0
    print(f"\n[Adam] {cfg.steps} iterations")
    print(f"  {'iter':>6} | {'loss':>10} | {'P(T,0)':>9} {'ref':>9} {'rel err':>9} {'e_L2':>9}")
    print("-" * 70)
    start = time.time()
    for step in range(1, cfg.steps + 1):
        angle = math.pi * min(step, cfg.steps) / cfg.steps
        for group in optimizer.param_groups:
            group["lr"] = cfg.lr_min + 0.5 * (cfg.lr0 - cfg.lr_min) * (1 + math.cos(angle))
        optimizer.zero_grad()
        t = cfg.T * torch.rand(samples.n_points, device=cfg.device)
        x = sample_in_ball(cfg, samples.n_points, cfg.R_train)
        # loss = mean(R1 R2), two independent estimates of R
        R1 = residual(
            cfg, problem, model, t, x, samples.n_t, samples.n_z, samples.n_c, samples.n_conv,
            keep_graph=True)
        R2 = residual(
            cfg, problem, model, t, x, samples.n_t, samples.n_z, samples.n_c, samples.n_conv,
            keep_graph=True)
        loss = (R1 * R2).mean()
        loss_value = loss.item()
        if not math.isfinite(loss_value):
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad()
            continue
        optimizer.step()

        # keep the parameters with the lowest running loss
        if running_loss is None:
            running_loss = loss_value
        else:
            running_loss = 0.98 * running_loss + 0.02 * loss_value
        if step >= cfg.guard_start and step % cfg.checkpoint_every == 0 and running_loss < best_running_loss:
            best_running_loss = running_loss
            best_state = copy.deepcopy(net.state_dict())
            best_step = step

        if step % 500 == 0 or step == 1 or (step <= 1000 and step % 100 == 0):
            P = value_at_T0(cfg, model)
            rel = abs(P - P_ref) / abs(P_ref)
            e_L2 = global_error(cfg, problem, model, monitor)
            elapsed = time.time() - start
            print(f"  {step:6d} | {loss_value:10.3e} | {P:9.6f} {P_ref:9.6f} {rel:9.3e} {e_L2:9.3e}"
                f"   [{elapsed:.0f} s]", flush=True)

    if running_loss is not None and math.isfinite(best_running_loss) and running_loss > best_running_loss:
        net.load_state_dict(best_state)
        print(f"\n  final model: stored parameters of iteration {best_step}")
    return time.time() - start


# P on 0 <= x1 <= R0 at 21 times (Table 3, Figures 17-20)
def dense_profiles(cfg, model):
    times = np.linspace(0.0, cfg.T, 21)
    s = torch.linspace(0.0, cfg.R0, 301, device=cfg.device)
    profiles = []
    for t_value in times:
        t = torch.full((s.numel(),), float(t_value), device=cfg.device)
        profiles.append(density_at(model, t, x1_axis(cfg, s)).cpu().numpy())
    return times, s, profiles


def save(cfg, net, samples, P, P_ref, wall, times, s, profiles, n_params):
    if cfg.classical:
        operator = "classical"
    else:
        operator = f"frac{cfg.gamma:g}"
    name = f"mcpinn_{cfg.test}_{operator}_d{cfg.dim}_a{cfg.alpha:g}_k{cfg.kappa:g}_rt1.5_s{cfg.steps}_unb.npz"
    path = os.path.join(cfg.outdir, name)
    os.makedirs(cfg.outdir, exist_ok=True)
    fields = {
        # final values
        "final_u_avg": float(P),
        "u_exact": float(P_ref),             # exact or reference P(T, 0)
        "wall_time_s": float(wall),
        "sec_per_step": float(wall / cfg.steps),
        "n_params": int(n_params),

        # settings
        "DIM": int(cfg.dim),
        "ALPHA": float(cfg.alpha),
        "GAMMA": float(cfg.gamma),
        "KAPPA": float(cfg.kappa),
        "T": float(cfg.T),
        "STEPS": int(cfg.steps),
        "NPTS": int(samples.n_points),
        "NT": int(samples.n_t),
        "NZ": int(samples.n_z),
        "NC": int(samples.n_c),
        "NCONV": int(samples.n_conv),

        # P on 0 <= x1 <= R0 at 21 times
        "dprof_times": times,
        "dprof_s": s.cpu().numpy(),
        "dprof_pred": np.array(profiles),
    }
    # np.savez(path, **fields) saves every entry of the dictionary under its name
    np.savez(path, **fields)
    torch.save(net.state_dict(), path.replace(".npz", ".pt"))
    print(f"\n  results saved -> {os.path.abspath(path)}  (network weights -> .pt)")
    return path


def run_mcfpinn(cfg, samples):
    seed_everything(cfg.seed)
    problem = ManufacturedProblem(cfg, cfg.test)

    # reference solution for d = 2 without source
    monitor = None
    if cfg.dim == 2 and problem.free:
        monitor = ReferenceMonitor(cfg)
    P_ref = problem.exact_value_T0()
    if monitor is not None:
        P_ref = monitor.P_T0

    print_setup(cfg, samples)
    net = PINNNetwork(cfg).to(cfg.device)
    model = PINNModel(cfg, net)
    n_params = 0
    for param in net.parameters():
        n_params += param.numel()
    print(f"  network parameters: {n_params:,}")

    wall = train(cfg, problem, net, model, samples, P_ref, monitor)
    P = value_at_T0(cfg, model)
    print(f"\n  RESULT: MC-fPINN, d = {cfg.dim}, gamma = {cfg.gamma}: P(T,0) = {P:.6f}, time {wall:.0f} s")

    times, s, profiles = dense_profiles(cfg, model)
    path = save(cfg, net, samples, P, P_ref, wall, times, s, profiles, n_params)

    if monitor is not None:
        grid = torch.linspace(-cfg.R0, cfg.R0, 121, device=cfg.device)
        g1, g2 = torch.meshgrid(grid, grid, indexing="ij")
        x = torch.stack([g1.reshape(-1), g2.reshape(-1)], 1)
        t = torch.full((x.shape[0],), cfg.T, device=cfg.device)
        plane_T = density_at(model, t, x).cpu().numpy()
        plane_T = plane_T.astype(float).reshape(121, 121)
        monitor.compare_and_save(path, times, s, profiles, grid, plane_T, method="pinn")
    return path
