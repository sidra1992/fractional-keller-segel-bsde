# One complete run
import os

from .config import seed_everything
from .evaluation import diagnostics, radial_profiles, dense_profiles, plane_profile
from .network import ModeNetwork
from .output import file_suffix, common_fields, diagnostic_fields, save_results
from .paths import sample_paths
from .problems import ManufacturedProblem, BenchmarkProblem
from .problems.checks import check_manufactured, check_benchmark, oracle_residual
from .reference_monitor import ReferenceMonitor
from .training import train


def operator_name(cfg):
    if cfg.classical:
        return "Laplacian (gamma = 1)"
    return f"fractional Laplacian (gamma = {cfg.gamma})"


# settings (Table 1)
def print_setup(cfg, stopped_fraction, value_line):
    line = "=" * 84
    operator = operator_name(cfg)
    h = cfg.T / cfg.n_steps
    jumps_per_step = cfg.lam * h
    stopped_percent = 100 * stopped_fraction
    print("")
    print(line)
    print(f"  d = {cfg.dim}, alpha = {cfg.alpha}, {operator}, kappa = {cfg.kappa}, T = {cfg.T}")
    print(f"  SOE: N = {cfg.n_modes}, delta = {cfg.delta:g}")
    split = f"sigma_r = {cfg.sigma_r:.4f}, lambda = {cfg.lam:.2f}"
    print(f"  {split}, lambda h = {jumps_per_step:.4f}, N_max = {cfg.jump_cap}")
    print(f"  R0 = {cfg.R0:.2f}, R_F = {cfg.RF:.2f}, paths stopped at R_F: {stopped_percent:.2f}%")
    print(f"  {value_line}")
    print(line)


# stopped paths (Tables 1 and 10)
def stopped_fraction_of_paths(cfg):
    paths = sample_paths(cfg, 2048, cfg.n_steps)
    return paths.stopped.float().mean().item()


def print_result(cfg, result, value_line):
    line = "=" * 84
    operator = operator_name(cfg)
    print("")
    print(line)
    print(f"  RESULT: d = {cfg.dim}, alpha = {cfg.alpha}, {operator}, kappa = {cfg.kappa}")
    print(f"  {value_line}")
    ours = f"ours: P(T,0) = {result.final_P_T0:.6f}, e_(T,0) = {result.final_rel_error:.3e}"
    print(f"  {ours}, e_L2 = {result.final_global_l2:.3e}")
    print(f"  P0 - (-Lap)^g M/Gamma(a) - chi + I_t f = {result.final_check:.6f}   (should be close to P(T,0))")
    print(f"  time = {result.wall_time:.0f} s")
    print(line)


# Table 5 and the mode residual
def print_diagnostics(diag, show_table_5):
    if show_table_5:
        c_ours = 100 * diag["error_c"][0]
        c_exact = 100 * diag["error_c"][1]
        grad_c_ours = 100 * diag["error_grad_c"][0]
        grad_c_exact = 100 * diag["error_grad_c"][1]
        chi = 100 * diag["error_chi"][-1]
        P = 100 * diag["error_P"][-1]
        print("")
        print("  at t = T (in brackets: from the exact P):")
        c_text = f"c {c_ours:.1f}% ({c_exact:.1f}%), kappa grad c {grad_c_ours:.1f}% ({grad_c_exact:.1f}%)"
        print(f"    {c_text}, chi {chi:.1f}%, P {P:.1f}%")
    largest = 100 * max(diag["error_mode"])
    print(f"  largest relative residual of the mode equations: {largest:.1f}%")


def run_keller_segel(cfg):
    seed_everything(cfg.seed)

    # spectral reference (d = 2)
    monitor = None
    if cfg.script == "d2_reference":
        monitor = ReferenceMonitor(cfg)

    problem = ManufacturedProblem(cfg, cfg.test)
    operator = operator_name(cfg)
    print(f"\n  checks before training (test {cfg.test}, {operator}):")
    check_manufactured(cfg, problem)

    P_ref = problem.exact_value_T0()
    if not problem.free:
        value_line = f"exact P(T,0) = {P_ref:.6f}"
    elif monitor is not None:
        P_ref = monitor.P_T0
        value_line = f"reference P(T,0) = {P_ref:.6f} (spectral)"
    else:
        value_line = "no exact solution"
    stopped = stopped_fraction_of_paths(cfg)
    print_setup(cfg, stopped, value_line)
    if cfg.run_oracle and not problem.free:
        oracle_residual(cfg, problem, cfg.oracle_paths)

    net = ModeNetwork(cfg).to(cfg.device)
    if monitor is not None:
        ref_label = "ref"
    else:
        ref_label = "exact"
    result = train(cfg, problem, net, P_ref, monitor, ref_label)
    print_result(cfg, result, value_line)

    diag = diagnostics(cfg, problem, net)
    print_diagnostics(diag, show_table_5=not problem.free)

    profiles = radial_profiles(cfg, problem, net)
    dense_times, dense_s, dense_P = dense_profiles(cfg, net)
    operator, suffix = file_suffix(cfg)
    name = f"ks_{cfg.test}_{operator}_d{cfg.dim}_a{cfg.alpha:g}_k{cfg.kappa:g}{suffix}.npz"
    path = os.path.join(cfg.outdir, name)
    fields = common_fields(cfg, result, profiles, P_ref)
    fields.update(diagnostic_fields(diag))
    fields["STOPPED_FRAC"] = float(stopped)
    # P on 0 <= x1 <= R0 at 21 times
    fields["dprof_times"] = dense_times
    fields["dprof_s"] = dense_s.cpu().numpy()
    fields["dprof_pred"] = dense_P
    save_results(path, fields, net)

    if monitor is not None:
        grid, plane_T = plane_profile(cfg, net)
        monitor.compare_and_save(path, dense_times, dense_s, dense_P, grid, plane_T)
    return path


def run_benchmark(cfg):
    seed_everything(cfg.seed)
    problem = BenchmarkProblem(cfg)

    operator = operator_name(cfg)
    print(f"\n  checks before training (benchmark, {operator}):")
    check_benchmark(cfg, problem)
    P_ref, P_soe = problem.reference_values()

    stopped = stopped_fraction_of_paths(cfg)
    model_error = 100 * (P_soe - P_ref) / P_ref
    value_line = f"exact P(T,0) = {P_ref:.6f}, SOE model {P_soe:.6f} (model error {model_error:+.2f}%)"
    print_setup(cfg, stopped, value_line)

    net = ModeNetwork(cfg).to(cfg.device)
    result = train(cfg, problem, net, P_ref)
    print_result(cfg, result, value_line)

    profiles = radial_profiles(cfg, problem, net)
    operator, suffix = file_suffix(cfg)
    path = os.path.join(cfg.outdir, f"bench_{operator}_d{cfg.dim}{suffix}.npz")
    fields = common_fields(cfg, result, profiles, P_ref)
    save_results(path, fields, net)
    return path
