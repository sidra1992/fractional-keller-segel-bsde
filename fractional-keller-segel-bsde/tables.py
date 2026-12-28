# Tables 1-12 of the paper, made from the saved runs
# (for d = 1, Table 3 also uses the reference solutions made by reference.py)
import math
import os

import numpy as np

from ks_bsde.soe import soe, soe_sum, soe_model_P_T0

FOLDER = "results"       # runs of the paper; "new_results" for new runs

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, FOLDER)
if FOLDER == "results":
    MCFPINN_RESULTS = os.path.join(HERE, "mcfpinn", "results")
else:
    MCFPINN_RESULTS = os.path.join(HERE, FOLDER, "mcfpinn")
TAG = "_s50000_rt1.5_hardic"
# (file name, gamma)
OPERATORS = [
    ("classical", "1"),
    ("frac0.75", "0.75"),
]

# SOE of the paper
T = 0.5
EPS = 1e-3
DELTA = 1e-2
K = 100              # time steps of the method, h = T/K


def load(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        return None
    return np.load(path)


def ours(test, operator, d, alpha="0.4", kappa="0.5", extra=""):
    return load(RESULTS, f"ks_{test}_{operator}_d{d}_a{alpha}_k{kappa}{extra}{TAG}.npz")


def mcfpinn(operator, d):
    return load(MCFPINN_RESULTS, f"mcpinn_free_{operator}_d{d}_a0.4_k0.5_rt1.5_s50000_unb.npz")


def percent(value):
    return f"{100 * value:.2f}%"


def signed_percent(value):
    return f"{100 * value:+.2f}%"


# std of P(T, 0) over the last n iterations
def last_window_std(z, n=10000):
    mask = z["steps"] > int(z["STEPS"]) - n
    values = z["u_avg"][mask]
    return float(np.std(values))


# P_SOE(T, 0) of the benchmark: exact solution of the equation with the SOE kernel
def soe_model_value(z):
    d = int(z["DIM"])
    alpha = float(z["ALPHA"])
    T = float(z["T"])
    gamma = float(z["GAMMA"])
    a = 1 / (2 * d)                     # P0 = exp(-a |x|^2)
    delta = float(z["DT_SOE"])
    rates, weights = soe(alpha, EPS, delta, T)
    value = soe_model_P_T0(rates, weights, d, gamma, math.gamma(alpha), a, T)
    return float(value)


# relative L2 error on [0, T] x [0, R0], trapezoidal rule (e_L2 of (3.1) for a radial P)
def l2_error_on_axis(times, x1, P, P_ref):
    numerator_x = np.trapezoid((P - P_ref) ** 2, x1, axis=1)
    denominator_x = np.trapezoid(P_ref ** 2, x1, axis=1)
    numerator = np.trapezoid(numerator_x, times)
    denominator = np.trapezoid(denominator_x, times)
    return math.sqrt(numerator / denominator)


# d = 1 reference interpolated to x1
def reference_on_grid(ref, x1):
    rows = []
    for i in range(len(ref["t"])):
        rows.append(np.interp(x1, ref["r"], ref["P_ref"][i]))
    return np.array(rows)


def reference_d1(operator):
    if operator == "classical":
        return load(RESULTS, "reference_ks1d_classical.npz")
    return load(RESULTS, "reference_ks1d.npz")


# row of Table 3: reference, P_ref(T, 0), ours, e_(T,0), e_L2
# reference: spectral (d = 1, 2), MC-fPINN (d = 100, 500)
def free_row(operator, d):
    z = ours("free", operator, d)
    if z is None:
        return None
    times = z["dprof_times"]
    x1 = z["dprof_s"]
    if d == 1:
        ref = reference_d1(operator)
        if ref is None:
            return None
        name = "spectral"
        P_ref = reference_on_grid(ref, x1)
        assert np.allclose(ref["t"], times)
    elif d == 2:
        ref = load(RESULTS, f"ks_free_{operator}_d2_a0.4_k0.5{TAG}_vs_reference.npz")
        if ref is None:
            return None
        name = "spectral"
        P_ref = ref["P_ref"]
        assert np.allclose(ref["t"], times) and np.allclose(ref["r"], x1)
    else:
        ref = mcfpinn(operator, d)
        if ref is None:
            return None
        name = "MC-fPINN"
        P_ref = ref["dprof_pred"]
        assert np.allclose(ref["dprof_times"], times) and np.allclose(ref["dprof_s"], x1)
    value = float(z["final_u_avg"])
    value_ref = float(P_ref[-1, 0])
    e_centre = abs(value - value_ref) / abs(value_ref)
    e_l2 = l2_error_on_axis(times, x1, z["dprof_pred"], P_ref)
    return name, value_ref, value, e_centre, e_l2


def table_1():
    print("\nTable 1: constants of the forward process, gamma = 0.75, r = 0.3 (smooth test)")
    print(f"{'d':>5} {'sigma_r':>8} {'lambda':>8} {'lambda h':>9} {'N_max':>6} {'R0':>7} {'R_F':>8} {'stopped':>8}")
    for d in (1, 100, 500, 1000):
        z = ours("smooth", "frac0.75", d)
        if z is None:
            print(f"{d:5d}   --")
            continue
        sigma = float(z["SIG_SPLIT"])
        lam = float(z["LAM_SPLIT"])
        h = float(z["T"]) / int(z["NS"])
        n_max = int(z["J_CAP"])
        R0 = float(z["R0"])
        R_far = float(z["R_FAR"])
        stopped = float(z["STOPPED_FRAC"])
        print(f"{d:5d} {sigma:8.3f} {lam:8.2f} {lam * h:9.4f} {n_max:6d} {R0:7.2f} {R_far:8.2f} {percent(stopped):>8}")


def table_2(summary):
    print("\nTable 2: benchmark (kappa = 0, f = 0) at (T, 0)")
    print(f"{'gamma':>5} {'d':>4} {'exact':>7} {'SOE model':>9} {'ours':>7} {'model':>7} {'solver':>7} {'total':>7} "
          f"{'e_L2':>6}")
    for operator, gamma in OPERATORS:
        for d in (1, 100, 500):
            z = load(RESULTS, f"bench_{operator}_d{d}{TAG}.npz")
            if z is None:
                print(f"{gamma:>5} {d:4d}   --")
                continue
            exact = float(z["u_exact"])
            model = soe_model_value(z)
            value = float(z["final_u_avg"])
            e_l2 = float(z["final_global_l2"])
            summary[("benchmark", gamma, d)] = e_l2
            model_error = signed_percent((model - exact) / exact)
            solver_error = signed_percent((value - model) / exact)
            total_error = signed_percent((value - exact) / exact)
            print(f"{gamma:>5} {d:4d} {exact:7.4f} {model:9.4f} {value:7.4f} {model_error:>7} {solver_error:>7} "
                  f"{total_error:>7} {percent(e_l2):>6}")


def table_3(summary):
    print("\nTable 3: equation without source (f = 0, kappa = 0.5)")
    print(f"{'gamma':>5} {'d':>4} {'reference':>9} {'P_ref':>7} {'ours':>7} {'e_(T,0)':>8} {'e_L2':>6}")
    for operator, gamma in OPERATORS:
        for d in (1, 2, 100, 500):
            row = free_row(operator, d)
            if row is None:
                print(f"{gamma:>5} {d:4d}   --")
                continue
            name, value_ref, value, e_centre, e_l2 = row
            summary[("without source", gamma, d)] = e_l2
            print(f"{gamma:>5} {d:4d} {name:>9} {value_ref:7.4f} {value:7.4f} {percent(e_centre):>8} {percent(e_l2):>6}")

    print("  MC-fPINN against the spectral reference (Section 3.3):")
    for operator, gamma in OPERATORS:
        z = mcfpinn(operator, 1)
        ref = reference_d1(operator)
        if z is not None and ref is not None:
            P_ref = reference_on_grid(ref, z["dprof_s"])
            e_l2 = l2_error_on_axis(z["dprof_times"], z["dprof_s"], z["dprof_pred"], P_ref)
            print(f"    gamma = {gamma}, d = 1: e_L2 = {percent(e_l2)}")
        e = load(MCFPINN_RESULTS, f"mcpinn_free_{operator}_d2_a0.4_k0.5_rt1.5_s50000_unb_vs_reference.npz")
        if e is not None:
            e_l2 = float(e["err_global_l2"])
            print(f"    gamma = {gamma}, d = 2: e_L2 = {percent(e_l2)}")

    print("  gamma = 0.75: std of P(T, 0) over the last 10^4 iterations, largest relative mode residual:")
    for d in (100, 500):
        z = ours("free", "frac0.75", d)
        if z is not None:
            std = last_window_std(z)
            residual = np.max(z["diag_mode"])
            print(f"    d = {d}: std {std:.4f}, mode residual {100 * residual:.1f}%")


def manufactured_row(z):
    exact = float(z["u_exact"])
    value = float(z["final_u_avg"])
    e_centre = float(z["final_rel_err"])
    e_l2 = float(z["final_global_l2"])
    return exact, value, e_centre, e_l2


def table_4(summary):
    print("\nTable 4: manufactured solutions")
    print(f"{'gamma':>5} {'test':>8} {'d':>5} {'exact':>7} {'ours':>7} {'e_(T,0)':>8} {'e_L2':>6}")
    tests = [
        ("smooth", (1, 100, 500, 1000)),
        ("singular", (1, 100, 500)),
    ]
    for operator, gamma in OPERATORS:
        for test, dims in tests:
            for d in dims:
                z = ours(test, operator, d)
                if z is None:
                    print(f"{gamma:>5} {test:>8} {d:5d}   --")
                    continue
                exact, value, e_centre, e_l2 = manufactured_row(z)
                summary[(test + " test", gamma, d)] = e_l2
                print(f"{gamma:>5} {test:>8} {d:5d} {exact:7.4f} {value:7.4f} {percent(e_centre):>8} {percent(e_l2):>6}")


def table_5():
    print("\nTable 5: smooth test, gamma = 0.75, at t = T (in brackets: estimator applied to the exact density)")
    print(f"{'d':>5} {'c':>15} {'kappa grad c':>15} {'chi':>7} {'P':>7}")
    for d in (100, 500, 1000):
        z = ours("smooth", "frac0.75", d)
        if z is None:
            print(f"{d:5d}   --")
            continue
        assert abs(z["diag_times"][-1] - float(z["T"])) < 1e-12
        c = z["diag_c"]
        gc = z["diag_gc"]
        print(f"{d:5d} {100 * c[0]:5.1f}% ({100 * c[1]:4.1f}%) {100 * gc[0]:5.1f}% ({100 * gc[1]:4.1f}%) "
              f"{100 * z['diag_echi'][-1]:6.1f}% {100 * z['diag_eP'][-1]:6.1f}%")


# N, max relative kernel error on [delta, T], e_I, s_max h
def soe_quality(alpha, eps, delta):
    s, w = soe(alpha, eps, delta, T)
    tau = np.exp(np.linspace(math.log(delta), math.log(T), 20000))
    kernel = tau ** (alpha - 1)
    kernel_error = np.max(np.abs(soe_sum(tau, s, w) - kernel) / kernel)
    # e_I: relative error of I^alpha[1](T); Gamma(alpha) cancels
    exact = T ** alpha / alpha
    soe_integral = np.sum(w / s * (1 - np.exp(-s * T)))          # int_0^T of the SOE
    e_I = (soe_integral - exact) / exact
    stiffness = s.max() * T / K                                   # s_max h
    return len(w), kernel_error, e_I, stiffness


def tables_6_7():
    h = T / K
    print(f"\nTable 6: alpha = 0.4, delta = {DELTA:g}, T = {T}, h = {h:g}")
    print(f"  {'eps':>7} {'N':>3} {'kernel error':>13} {'e_I':>8} {'s_max h':>8}")
    for eps in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
        N, error, e_I, stiff = soe_quality(0.4, eps, DELTA)
        print(f"  {eps:7.0e} {N:3d} {error:13.1e} {100 * e_I:+7.1f}% {stiff:8.1f}")

    print(f"\nTable 7: eps = {EPS:g}, T = {T}, h = {h:g}")
    print(f"  {'alpha':>5} {'delta':>6} {'N':>3} {'s_max h':>8} {'e_I':>8}")
    for alpha in [0.2, 0.4, 0.7]:
        for delta in [1e-2, 1e-3, 1e-4]:
            N, error, e_I, stiff = soe_quality(alpha, EPS, delta)
            print(f"  {alpha:5.1f} {delta:6.0e} {N:3d} {stiff:8.1f} {100 * e_I:+7.1f}%")


def table_8():
    print("\nTable 8: smooth test, d = 100, gamma = 0.75: order alpha")
    print(f"{'alpha':>5} {'delta':>6} {'N':>3} {'e_I':>7} {'exact':>7} {'ours':>7} {'e_(T,0)':>8} {'e_L2':>6}")
    cases = [
        ("0.2", 1e-2, ""),
        ("0.4", 1e-2, ""),
        ("0.6", 1e-2, ""),
        ("0.8", 1e-2, ""),
        ("0.2", 1e-4, "_delta0.0001"),
    ]
    for alpha, delta, extra in cases:
        n_modes, error, e_I, stiff = soe_quality(float(alpha), EPS, delta)
        z = ours("smooth", "frac0.75", 100, alpha=alpha, extra=extra)
        if z is None:
            print(f"{alpha:>5} {delta:6.0e} {n_modes:3d} {100 * e_I:+6.1f}%   --")
            continue
        assert int(z["NM"]) == n_modes
        exact, value, e_centre, e_l2 = manufactured_row(z)
        print(f"{alpha:>5} {delta:6.0e} {n_modes:3d} {100 * e_I:+6.1f}% {exact:7.4f} {value:7.4f} "
              f"{percent(e_centre):>8} {percent(e_l2):>6}")


def table_9():
    print("\nTable 9: smooth test, d = 100, gamma = 0.75: chemotactic sensitivity kappa")
    print(f"{'kappa':>5} {'exact':>7} {'ours':>7} {'e_(T,0)':>8} {'e_L2':>6}")
    for kappa in ("0.25", "0.5", "1", "2"):
        z = ours("smooth", "frac0.75", 100, kappa=kappa)
        if z is None:
            print(f"{kappa:>5}   --")
            continue
        exact, value, e_centre, e_l2 = manufactured_row(z)
        print(f"{kappa:>5} {exact:7.4f} {value:7.4f} {percent(e_centre):>8} {percent(e_l2):>6}")


def table_10():
    print("\nTable 10: smooth test, d = 100, alpha = 0.4: order gamma")
    print(f"{'gamma':>5} {'lambda h':>9} {'stopped':>8} {'exact':>7} {'ours':>7} {'e_(T,0)':>8} {'e_L2':>6}")
    operators = [
        ("frac0.25", "0.25"),
        ("frac0.5", "0.5"),
        ("frac0.75", "0.75"),
        ("classical", "1"),
    ]
    for operator, gamma in operators:
        z = ours("smooth", operator, 100)
        if z is None:
            print(f"{gamma:>5}   --")
            continue
        if operator == "classical":
            jumps_per_step = 0.0
        else:
            jumps_per_step = float(z["LAM_SPLIT"]) * float(z["T"]) / int(z["NS"])
        stopped = float(z["STOPPED_FRAC"])
        exact, value, e_centre, e_l2 = manufactured_row(z)
        print(f"{gamma:>5} {jumps_per_step:9.3f} {percent(stopped):>8} {exact:7.4f} {value:7.4f} "
              f"{percent(e_centre):>8} {percent(e_l2):>6}")


def table_11():
    print("\nTable 11: cost of the smooth test (50,000 iterations)")
    print(f"{'gamma':>5} {'d':>5} {'ms/it.':>7} {'total (min)':>12} {'parameters':>11}")
    for operator, gamma in OPERATORS:
        for d in (100, 500, 1000):
            z = ours("smooth", operator, d)
            if z is None:
                print(f"{gamma:>5} {d:5d}   --")
                continue
            ms_per_step = 1000 * float(z["sec_per_step"])
            minutes = float(z["wall_time_s"]) / 60
            n_params = int(z["n_params"])
            print(f"{gamma:>5} {d:5d} {ms_per_step:7.0f} {minutes:12.0f} {n_params:11,d}")


def table_12(summary):
    print("\nTable 12: summary of e_L2 (in %) from Tables 2, 3 and 4")
    dims = (1, 100, 500, 1000)
    header = f"{'test':>15}"
    for operator, gamma in OPERATORS:
        for d in dims:
            label = "g=" + gamma + ",d=" + str(d)
            header += f" {label:>13}"
    print(header)
    for test in ("benchmark", "without source", "smooth test", "singular test"):
        line = f"{test:>15}"
        for operator, gamma in OPERATORS:
            for d in dims:
                if (test, gamma, d) in summary:
                    line += f" {100 * summary[(test, gamma, d)]:13.2f}"
                else:
                    line += f" {'--':>13}"
        print(line)


def main():
    summary = {}
    table_1()
    table_2(summary)
    table_3(summary)
    table_4(summary)
    table_5()
    tables_6_7()
    table_8()
    table_9()
    table_10()
    table_11()
    table_12(summary)


if __name__ == "__main__":
    main()
