# Output files: .npz with the results, .pt with the network weights
import os

import numpy as np
import torch


# parts of the output file name
def file_suffix(cfg):
    if cfg.classical:
        operator = "classical"
    else:
        operator = f"frac{cfg.gamma:g}"
    suffix = ""
    # runs with delta other than 1e-2 (Table 8) get "_delta..." in the name
    if abs(cfg.delta - 1e-2) >= 1e-15:
        suffix += f"_delta{cfg.delta:g}"
    suffix += f"_s{cfg.steps}"
    # all runs: training paths start in |x| < 1.5 R0, time gates (2.28)
    suffix += "_rt1.5_hardic"
    return operator, suffix


# fields read by tables.py and figures.py (names kept from the saved results)
def common_fields(cfg, result, profiles, P_ref):
    s, times, predicted, exact = profiles
    return {
        # P(T,0) every 50 iterations
        "steps": np.array(result.steps),
        "u_avg": np.array(result.P_T0),

        # final values
        "final_u_avg": float(result.final_P_T0),
        "final_rel_err": float(result.final_rel_error),    # e_(T,0)
        "final_global_l2": float(result.final_global_l2),  # e_L2 of (3.1)
        "u_exact": float(P_ref),                           # exact or reference P(T, 0)
        "wall_time_s": float(result.wall_time),
        "sec_per_step": float(result.wall_time / cfg.steps),
        "n_params": result.n_params,

        # settings
        "DIM": int(cfg.dim),
        "ALPHA": float(cfg.alpha),
        "GAMMA": float(cfg.gamma),
        "KAPPA": float(cfg.kappa),
        "T": float(cfg.T),
        "DT_SOE": float(cfg.delta),        # delta
        "NM": int(cfg.n_modes),            # N
        "NS": int(cfg.n_steps),            # K
        "STEPS": int(cfg.steps),
        "R0": float(cfg.R0),
        "R_FAR": float(cfg.RF),
        "SIG_SPLIT": float(cfg.sigma_r),
        "LAM_SPLIT": float(cfg.lam),
        "J_CAP": int(cfg.jump_cap),        # N_max

        # profiles on the x1-axis at t = 0, T/4, T/2, 3T/4, T
        "prof_s": s.cpu().numpy(),
        "prof_times": np.array(times),
        "prof_pred": np.array(predicted),
        "prof_exact": np.array(exact),
    }


# errors at six times (Table 5, largest mode residual of Sec. 3.3)
def diagnostic_fields(diag):
    return {
        "diag_times": np.array(diag["times"]),
        "diag_eP": np.array(diag["error_P"]),
        "diag_echi": np.array(diag["error_chi"]),
        "diag_mode": np.array(diag["error_mode"]),
        "diag_c": np.array(diag["error_c"]),
        "diag_gc": np.array(diag["error_grad_c"]),
    }


def save_results(path, fields, net):
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    # np.savez(path, **fields) saves every entry of the dictionary under its name
    np.savez(path, **fields)
    torch.save(net.state_dict(), path.replace(".npz", ".pt"))
    full_path = os.path.abspath(path)
    print(f"\n  results saved -> {full_path}  (network weights -> .pt)")
