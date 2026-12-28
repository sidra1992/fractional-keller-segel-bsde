# Reference solution of the equation without source in d = 1 and d = 2 (Sec. 3.3, Table 3),
# computed with a Fourier spectral method.
# Two checks: the solution is computed again with half the time steps, and in d = 1 also
# with kappa = 0, where the exact solution (3.2) is known.
import os
import time

import numpy as np

from ks_bsde import reference_1d
from ks_bsde import reference_2d

# parameters (paper values)
DIM = 1              # 1 or 2
GAMMA = 0.75         # space-fractional order (paper: 0.75 and 1)
ALPHA = 0.4          # time-fractional order
KAPPA = 0.5          # chemotactic sensitivity
MU = 1.0             # mu in mu c - Lap c = P
T = 0.5              # final time
L = 32.0             # the box is [-L, L)^d
N_1D = 512           # Fourier modes, d = 1
N_2D = 128           # Fourier modes per direction, d = 2
NT = 400             # steps of the graded time grid
ITERS = 2            # corrector passes per time step
R0 = 6.0             # the reference is saved on 0 <= x1 <= R0

# P0 = exp(-a |x|^2), a = 1/(2d)
A_GAUSS = 1.0 / (2 * DIM)

# output folder (results/ holds the files of the paper)
OUTDIR = "new_results"

# same times and points as the saved profiles of the runs
# P[i, j] = P(TIMES[i], R[j]): P[-1] is t = T, P[-1, 0] is P(T, 0)
TIMES = np.linspace(0.0, T, 21)
R = np.linspace(0.0, R0, 301)


# max |P_half - P_ref| / max |P_ref| at t = T
#   P_ref: NT time steps;  P_half: NT/2 time steps
def relative_change(P_half, P_ref):
    difference = np.abs(P_half - P_ref).max()
    return float(difference / np.abs(P_ref).max())


# operator part of the result file names
def operator_name(gamma):
    if gamma >= 1.0:
        return "classical"
    return f"frac{gamma:g}"


# d = 1: nt time steps; P(t, x1) at TIMES (rows) and R (columns)
def solve_d1(nt, kappa):
    solver, snapshots = reference_1d.run_reference(
        nt, TIMES, ITERS, N=N_1D, L=L, alpha=ALPHA, gamma=GAMMA, kappa=kappa, mu=MU, a=A_GAUSS, T=T)
    rows = []
    for t in TIMES:
        P_hat = snapshots[float(t)]          # Fourier coefficients of P at t
        rows.append(reference_1d.reference_at(solver, P_hat, R))
    return np.array(rows)


# d = 2: nt time steps; P on the x1-axis at TIMES and R, and on the (x1, x2) plane at t = T
def solve_d2(nt, grid):
    solver, snapshots = reference_2d.run_reference(
        nt, N=N_2D, L=L, alpha=ALPHA, gamma=GAMMA, kappa=KAPPA, mu=MU, a=A_GAUSS, T=T, times=TIMES, iters=ITERS)
    rows = []
    for t in TIMES:
        P_hat = snapshots[float(t)]          # Fourier coefficients of P at t
        rows.append(reference_2d.reference_on_line(solver, P_hat, R))
    plane = reference_2d.reference_on_plane(solver, snapshots[float(T)], grid)
    return np.array(rows), plane


# exact P(T, 0) of the benchmark (3.2) in d = 1, from the saved benchmark run (None if it is missing)
def exact_benchmark_value():
    operator = operator_name(GAMMA)
    path = os.path.join("results", f"bench_{operator}_d1_s50000_rt1.5_hardic.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path)
    return float(data["u_exact"])


def reference_d1():
    settings = f"alpha={ALPHA}, gamma={GAMMA}, kappa={KAPPA}, mu={MU}, T={T}"
    print(f"reference solver d = 1: N={N_1D}, box [-{L:g},{L:g}), graded Nt={NT}, {settings}", flush=True)
    start = time.time()

    P_ref = solve_d1(NT, KAPPA)
    P_ref_T0 = float(P_ref[-1, 0])

    # check 1: half the time steps, at t = T
    P_half = solve_d1(NT // 2, KAPPA)
    change_time = relative_change(P_half[-1], P_ref[-1])
    # check 2: kappa = 0, P(T, 0) against the exact value of the benchmark
    P_kappa0 = solve_d1(NT, 0.0)
    P_T0_kappa0 = float(P_kappa0[-1, 0])

    print(f"P(T,0) = {P_ref_T0:.4f}")
    print(f"change at t = T with half the time steps: {change_time:.1e}")
    exact = exact_benchmark_value()
    if exact is None:
        print(f"kappa = 0: P(T,0) = {P_T0_kappa0:.6f}")
    else:
        print(f"kappa = 0: P(T,0) = {P_T0_kappa0:.6f}, exact (3.2): {exact:.6f}")
    elapsed = time.time() - start
    print(f"time {elapsed:.1f} s")

    if GAMMA >= 1.0:
        out = os.path.join(OUTDIR, "reference_ks1d_classical.npz")
    else:
        out = os.path.join(OUTDIR, "reference_ks1d.npz")
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(
        out,
        t=TIMES,
        r=R,
        P_ref=P_ref,
        P_ref_T0=P_ref_T0,
        P_ref_T0_kappa0=P_T0_kappa0,
        ref_own_err=change_time,
        REF_N=N_1D,
        REF_L=L,
        REF_NT=NT,
        REF_ITERS=ITERS,
        ALPHA=ALPHA,
        GAMMA=GAMMA,
        KAPPA=KAPPA,
        MU=MU,
        T=T,
        A_GAUSS=A_GAUSS)
    print(f"saved -> {os.path.abspath(out)}")


def reference_d2():
    settings = f"alpha={ALPHA}, gamma={GAMMA}, kappa={KAPPA}, mu={MU}, T={T}"
    print(f"reference solver d = 2: N={N_2D}, box [-{L:g},{L:g})^2, graded Nt={NT}, {settings}", flush=True)
    start = time.time()
    grid = np.linspace(-R0, R0, 121)

    P_ref, plane = solve_d2(NT, grid)
    P_ref_T0 = float(P_ref[-1, 0])

    # check: half the time steps, at t = T
    P_half, plane_half = solve_d2(NT // 2, grid)
    change_time = relative_change(P_half[-1], P_ref[-1])

    print(f"P(T,0) = {P_ref_T0:.4f}")
    print(f"change at t = T with half the time steps: {change_time:.1e}")
    elapsed = time.time() - start
    print(f"time {elapsed:.1f} s")

    if GAMMA >= 1.0:
        out = os.path.join(OUTDIR, "reference_ks2d_classical.npz")
    else:
        out = os.path.join(OUTDIR, "reference_ks2d.npz")
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(
        out,
        t=TIMES,
        r=R,
        P_ref=P_ref,
        grid_s=grid,
        grid_ref_T=plane,
        P_ref_T0=P_ref_T0,
        ref_own_err=change_time,
        REF_N=N_2D,
        REF_L=L,
        REF_NT=NT,
        REF_ITERS=ITERS,
        ALPHA=ALPHA,
        GAMMA=GAMMA,
        KAPPA=KAPPA,
        MU=MU,
        T=T,
        A_GAUSS=A_GAUSS)
    print(f"saved -> {os.path.abspath(out)}")


if DIM == 1:
    reference_d1()
elif DIM == 2:
    reference_d2()
else:
    raise ValueError("DIM must be 1 or 2")
