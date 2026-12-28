# Figures 3-32 of the paper, made from the saved runs and written to figures/ as .eps and .png.
# Figures 3-8: benchmark, d = 1, 100 and 500
# Figures 9-16: equation without source, d = 2, compared with the spectral reference
# Figures 17-20: equation without source, d = 100 and 500, compared with MC-fPINN
# Figures 21-26: smooth test, d = 100, 500 and 1000
# Figures 27-30: singular test, d = 100 and 500
# Figures 31-32: sum-of-exponentials approximation of the kernel
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ks_bsde.soe import soe, soe_sum

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
MCFPINN_RESULTS = os.path.join(HERE, "mcfpinn", "results")
FIGURES = os.path.join(HERE, "figures")
TAG = "_s50000_rt1.5_hardic"
# (operator part of the run file name, end of the figure file name, title)
OPERATORS = [
    ("classical", "_classical", r"$\gamma=1$"),
    ("frac0.75", "", r"$\gamma=0.75$"),
]

LW = 3.0
LW_THIN = 2.0
GRAY = "#555555"

# profile figures
SCALE = 2.0
COLOR_T0 = "#2a78d6"
COLOR_T = "#b7410e"
XLABEL = "$x_1$  (other coordinates $0$)"
YLABEL = "density $P(t, x_1, 0, \\ldots, 0)$"
PROFILE_STYLE = {
    "font.size": 14,
    "axes.labelsize": 18,
    "axes.titlesize": 24,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 16,
    "lines.linewidth": LW,
    "axes.linewidth": LW_THIN,
    "xtick.major.width": LW_THIN,
    "ytick.major.width": LW_THIN,
    "xtick.minor.width": LW_THIN,
    "ytick.minor.width": LW_THIN,
    "xtick.major.size": 7.0,
    "ytick.major.size": 7.0,
    "xtick.minor.size": 3.5,
    "ytick.minor.size": 3.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#ededed",
    "grid.linewidth": LW_THIN,
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}

# figures on the disk, d = 2
R0_D2 = 6.0
CMAP = "jet"
DISK_STYLE = {
    "font.size": 15,
    "axes.labelsize": 19,
    "axes.titlesize": 19,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "axes.linewidth": LW_THIN,
    "xtick.major.width": LW_THIN,
    "ytick.major.width": LW_THIN,
    "xtick.major.size": 7.0,
    "ytick.major.size": 7.0,
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}

# SOE figures
T = 0.5
EPS = 1e-3
DELTA = 1e-2
GRAY_LAYER = "#e9e9e9"
GRAY_LINE = "#7a7a7a"
COLOR_KERNEL = "#222222"
COLOR_SOE = "#d9531e"
COLOR_MISSING = "#f4c7ad"    # opaque, no alpha in EPS
COLOR_ALPHA = {0.2: "#2a78d6", 0.4: "#d9531e", 0.7: "#1b9e77"}
SOE_STYLE = {
    "font.size": 14,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 15,
    "lines.linewidth": LW,
    "axes.linewidth": LW_THIN,
    "xtick.major.width": LW_THIN,
    "ytick.major.width": LW_THIN,
    "xtick.minor.width": LW_THIN,
    "ytick.minor.width": LW_THIN,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "xtick.minor.size": 3.5,
    "ytick.minor.size": 3.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "ps.fonttype": 42,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}


def set_style(style):
    plt.rcdefaults()
    plt.rcParams.update(style)


def load(folder, name):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        print("skipped (run not found):", name)
        return None
    return np.load(path)


def save(fig, name, eps_dpi=None):
    os.makedirs(FIGURES, exist_ok=True)
    eps_path = os.path.join(FIGURES, name + ".eps")
    png_path = os.path.join(FIGURES, name + ".png")
    fig.savefig(eps_path, format="eps", dpi=eps_dpi)
    fig.savefig(png_path, format="png", dpi=150)
    plt.close(fig)
    print("written:", name, ".eps .png")


# Figures 3-10 and 17-30: profiles along the x1-axis

# every step-th point and the last one
def marker_indices(n, step=20):
    indices = np.arange(0, n, step)
    if indices[-1] != n - 1:
        indices = np.append(indices, n - 1)
    return indices


# P(t, r) on 0 <= r <= R0 mirrored to -R0 <= x1 <= R0, one row per time
def mirror(r, P, step=25):
    n = len(r)
    r_left = -np.flip(r[1:])
    x = np.concatenate([r_left, r])
    P_left = np.flip(P[:, 1:], axis=1)
    P_full = np.concatenate([P_left, P], axis=1)
    every = np.arange(0, n, step)
    centre = n - 1
    markers_left = centre - np.flip(every[1:])
    markers_right = centre + every
    markers = np.concatenate([markers_left, markers_right])
    return x, P_full, markers


# P at t = 0 and t = T: exact or reference solution as lines, ours as markers
def profile_figure(x, P_line, P_ours, times, markers, line_label, xlabel, ylabel, title, name, fix_ylim=True):
    fig, ax = plt.subplots(figsize=(SCALE * 3.3, SCALE * 2.9))
    first = 0
    last = len(times) - 1
    for i, color in [(first, COLOR_T0), (last, COLOR_T)]:
        t = times[i]
        label = f"$t={t:g}$"
        ax.plot(x, P_line[i], color=color, lw=LW, label=label)
        ax.plot(x[markers], P_ours[i][markers], "s", ms=8, mfc="white", mec=color, mew=2.5)
    if fix_ylim:
        line_max = P_line.max()
        ours_max = P_ours.max()
        y_top = 1.6 * max(line_max, ours_max)
        ax.set_ylim(0, y_top)
    handles, labels = ax.get_legend_handles_labels()
    line_handle = plt.Line2D([], [], color=GRAY, lw=LW)
    marker_handle = plt.Line2D([], [], ls="", marker="s", ms=8, mfc="white", mec=GRAY, mew=2.5)
    handles.append(line_handle)
    handles.append(marker_handle)
    labels.append(line_label)
    labels.append("ours")
    ax.legend(handles, labels, frameon=False, fontsize=14, loc="upper right", handlelength=1.6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    save(fig, name)


def benchmark_figures():
    for d in [1, 100, 500]:
        for operator, suffix, gamma_label in OPERATORS:
            z = load(RESULTS, f"bench_{operator}_d{d}{TAG}.npz")
            if z is None:
                continue
            s = z["prof_s"].astype(float)
            P_exact = z["prof_exact"].astype(float)
            P_ours = z["prof_pred"].astype(float)
            times = z["prof_times"].astype(float)
            markers = marker_indices(len(s))
            if d == 1:
                xlabel = "$x$"
                ylabel = "density $P(t, x)$"
            else:
                xlabel = XLABEL
                ylabel = YLABEL
            title = f"profiles, $d={d}$"
            name = f"fig_ks_bench_d{d}_bsde_profiles{suffix}"
            profile_figure(s, P_exact, P_ours, times, markers, "exact", xlabel, ylabel, title, name)


def manufactured_figures():
    cases = [
        ("smooth", [100, 500, 1000]),
        ("singular", [100, 500]),
    ]
    for test, dims in cases:
        for d in dims:
            for operator, suffix, gamma_label in OPERATORS:
                z = load(RESULTS, f"ks_{test}_{operator}_d{d}_a0.4_k0.5{TAG}.npz")
                if z is None:
                    continue
                s = z["prof_s"].astype(float)
                P_exact = z["prof_exact"].astype(float)
                P_ours = z["prof_pred"].astype(float)
                times = z["prof_times"].astype(float)
                markers = marker_indices(len(s))
                title = f"{test} test, $d={d}$"
                name = f"fig_ks_{test}_d{d}_bsde_profiles{suffix}"
                profile_figure(s, P_exact, P_ours, times, markers, "exact", XLABEL, YLABEL, title, name)


def without_source_figures():
    # d = 2: spectral reference
    for operator, suffix, gamma_label in OPERATORS:
        e = load(RESULTS, f"ks_free_{operator}_d2_a0.4_k0.5{TAG}_vs_reference.npz")
        if e is None:
            continue
        r = e["r"].astype(float)
        times = e["t"].astype(float)
        P_ref_half = e["P_ref"].astype(float)
        P_ours_half = e["P_bsde"].astype(float)
        x, P_ref, markers = mirror(r, P_ref_half)
        x, P_ours, markers = mirror(r, P_ours_half)
        # gamma = 0.75: automatic y-range
        fix_ylim = operator == "classical"
        name = f"fig_ks_free_d2_bsde_profiles{suffix}"
        profile_figure(x, P_ref, P_ours, times, markers, "reference", "$x_1$  (with $x_2 = 0$)",
                       "density $P(t, x_1, 0)$", "profiles, $d=2$", name, fix_ylim=fix_ylim)

    # d = 100 and 500: MC-fPINN
    for d in [100, 500]:
        for operator, suffix, gamma_label in OPERATORS:
            z = load(RESULTS, f"ks_free_{operator}_d{d}_a0.4_k0.5{TAG}.npz")
            m = load(MCFPINN_RESULTS, f"mcpinn_free_{operator}_d{d}_a0.4_k0.5_rt1.5_s50000_unb.npz")
            if z is None or m is None:
                continue
            times = z["dprof_times"].astype(float)
            r = z["dprof_s"].astype(float)
            assert np.allclose(m["dprof_times"], times)
            assert np.allclose(m["dprof_s"], r)
            P_ours_half = z["dprof_pred"].astype(float)
            P_mc_half = m["dprof_pred"].astype(float)
            x, P_ours, markers = mirror(r, P_ours_half)
            x, P_mc, markers = mirror(r, P_mc_half)
            title = f"profiles, $d={d}$"
            name = f"fig_ks_free_d{d}_bsde_profiles{suffix}"
            profile_figure(x, P_mc, P_ours, times, markers, "MC-fPINN", XLABEL, YLABEL, title, name)


# Figures 11-16: no source, d = 2, at t = T on the disk |x| <= 6

def disk_figure(s, Z, r2, vmin, vmax, title, colorbar_label, name):
    fig, ax = plt.subplots(figsize=(4.4, 3.7))
    # margin of two grid cells beyond R0
    ring = R0_D2 + 2 * (s[1] - s[0])
    Z_shown = np.where(r2 <= ring ** 2, Z, np.nan)
    extent = [s[0], s[-1], s[0], s[-1]]
    image = ax.imshow(Z_shown.T, origin="lower", extent=extent, cmap=CMAP, vmin=vmin, vmax=vmax,
                      interpolation="bilinear")
    circle = plt.Circle((0, 0), R0_D2, transform=ax.transData)
    image.set_clip_path(circle)
    ax.set_xlim(-1.02 * R0_D2, 1.02 * R0_D2)
    ax.set_ylim(-1.02 * R0_D2, 1.02 * R0_D2)
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_yticks([-6, -3, 0, 3, 6])
    ax.set_aspect("equal")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$", labelpad=0)
    ax.set_title(title, pad=24)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.formatter.set_powerlimits((-2, 2))
    colorbar.formatter.set_useMathText(True)
    colorbar.update_ticks()
    offset_text = colorbar.ax.yaxis.get_offset_text()
    offset_text.set_fontsize(14)
    colorbar.set_label(colorbar_label, fontsize=17)
    colorbar.ax.tick_params(labelsize=15, width=LW_THIN)
    colorbar.outline.set_linewidth(LW_THIN)
    fig.tight_layout()
    save(fig, name, eps_dpi=300)


# P_theta and P_ref on one colour scale, and |P_theta - P_ref|
def disk_figures():
    for operator, suffix, gamma_label in OPERATORS:
        e = load(RESULTS, f"ks_free_{operator}_d2_a0.4_k0.5{TAG}_vs_reference.npz")
        if e is None:
            continue
        s = e["grid_s"].astype(float)
        P_ours = e["grid_bsde_T"].astype(float)
        P_ref = e["grid_ref_T"].astype(float)
        X1, X2 = np.meshgrid(s, s, indexing="ij")
        r2 = X1 ** 2 + X2 ** 2
        disk = r2 <= R0_D2 ** 2
        error = np.abs(P_ours - P_ref)
        ours_max = P_ours[disk].max()
        ref_max = P_ref[disk].max()
        vmax = float(max(ours_max, ref_max))
        error_max = float(error[disk].max())
        disk_figure(s, P_ours, r2, 0.0, vmax, f"ours, {gamma_label}", r"$P_\theta(T,x)$",
                    f"fig_ks_free_d2_network{suffix}")
        disk_figure(s, P_ref, r2, 0.0, vmax, f"reference, {gamma_label}", r"$P_{\mathrm{ref}}(T,x)$",
                    f"fig_ks_free_d2_reference{suffix}")
        disk_figure(s, error, r2, 0.0, error_max, f"absolute error, {gamma_label}",
                    r"$|P_\theta(T,x)-P_{\mathrm{ref}}(T,x)|$", f"fig_ks_free_d2_error{suffix}")


# Figures 31-32: sum-of-exponentials approximation

def soe_figures():
    log_min = math.log(1e-4)
    log_max = math.log(T)
    log_tau = np.linspace(log_min, log_max, 3000)
    tau = np.exp(log_tau)

    # Figure 31: kernel and approximation, alpha = 0.4
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    s, w = soe(0.4, EPS, DELTA, T)
    kernel = tau ** (0.4 - 1)
    approx = soe_sum(tau, s, w)
    N = len(w)
    ax.axvspan(tau[0], DELTA, color=GRAY_LAYER, lw=0, zorder=0)
    layer = tau <= DELTA
    ax.fill_between(tau[layer], approx[layer], kernel[layer], color=COLOR_MISSING, lw=0, zorder=1)
    ax.loglog(tau, kernel, "-", color=COLOR_KERNEL, lw=LW, zorder=3, label=r"$\tau^{\alpha-1}$")
    ax.loglog(tau, approx, "--", color=COLOR_SOE, lw=LW, zorder=4, label=fr"SOE, $N={N}$")
    ax.axvline(DELTA, color=GRAY_LINE, lw=LW_THIN, ls=":", zorder=2)
    arrow = {"arrowstyle": "->", "color": "#8a3a12", "lw": LW_THIN, "shrinkA": 2, "shrinkB": 2}
    ax.annotate("missing\nmemory", xy=(2.2e-4, 110), xytext=(2.2e-4, 18), fontsize=15, color="#8a3a12",
                ha="center", va="center", zorder=5, arrowprops=arrow)
    ax.text(1.25e-4, 1.25, r"initial layer $(0,\delta)$", fontsize=14, color=GRAY, va="bottom", zorder=5)
    ax.set_xlim(tau[0], T)
    ax.set_ylim(1.2, 400)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("kernel")
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.5, -0.24, r"Kernel and approximation, $\alpha=0.4$", transform=ax.transAxes, fontsize=24,
            ha="center", va="top")
    save(fig, "fig_soe_kernel_csiam")

    # Figure 32: relative error, alpha = 0.2, 0.4, 0.7
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    ax.axvspan(tau[0], DELTA, color=GRAY_LAYER, lw=0, zorder=0)
    ax.axvline(DELTA, color=GRAY_LINE, lw=LW_THIN, ls=":", zorder=1)
    ax.axhline(EPS, color=GRAY_LINE, lw=LW_THIN, ls="-.", zorder=1)
    # (alpha, line style, line width, zorder)
    curves = [
        (0.2, (0, (5, 2)), LW_THIN, 2),
        (0.7, (0, (1.5, 1.5)), LW_THIN, 2),
        (0.4, "-", LW, 3),
    ]
    lines = {}
    for alpha, line_style, line_width, z in curves:
        s, w = soe(alpha, EPS, DELTA, T)
        kernel = tau ** (alpha - 1)
        approx = soe_sum(tau, s, w)
        error = np.abs(approx - kernel) / kernel
        label = rf"$\alpha={alpha}$"
        plotted = ax.loglog(tau, error, ls=line_style, color=COLOR_ALPHA[alpha], lw=line_width, zorder=z,
                            label=label)
        lines[alpha] = plotted[0]
    ax.text(T, EPS * 1.5, r"tolerance $\epsilon$", fontsize=14, color=GRAY, ha="right", va="bottom")
    ax.set_ylim(1e-6, 3)
    ax.set_xlim(tau[0], T)
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel("relative error")
    # legend order alpha = 0.2, 0.4, 0.7
    handles = [lines[0.2], lines[0.4], lines[0.7]]
    labels = [r"$\alpha=0.2$", r"$\alpha=0.4$", r"$\alpha=0.7$"]
    ax.legend(handles, labels, frameon=False, loc="lower left")
    ax.text(0.5, -0.24, "Relative error of the approximation", transform=ax.transAxes, fontsize=24,
            ha="center", va="top")
    save(fig, "fig_soe_error_csiam_lemma7")


def main():
    set_style(PROFILE_STYLE)
    benchmark_figures()
    without_source_figures()
    manufactured_figures()
    set_style(DISK_STYLE)
    disk_figures()
    set_style(SOE_STYLE)
    soe_figures()


if __name__ == "__main__":
    main()
