# One run of the paper (Sec. 3); the settings of all runs are in commands.txt
#   METHOD = "ours":    TEST = "benchmark" (Sec. 3.2), "free" (Sec. 3.3), "smooth" or "singular" (Sec. 3.4-3.6)
#   (DIM = 2, TEST = "free": compared with the reference solution)
#   METHOD = "mcfpinn": MC-fPINN, the reference method of Sec. 3.3
import os

from ks_bsde.config import Config
from ks_bsde.runs import run_benchmark, run_keller_segel
from mcfpinn.run import Samples, run_mcfpinn

# parameters (paper defaults)
METHOD = "ours"      # "ours" or "mcfpinn"
TEST = "smooth"      # "benchmark", "free", "smooth", "singular"
DIM = 100            # dimension d
ALPHA = 0.4          # time-fractional order, 0 < alpha < 1
GAMMA = 0.75         # space-fractional order, 0 < gamma <= 1 (1 = Laplacian)
KAPPA = 0.5          # chemotactic sensitivity (not used in the benchmark)
DELTA = 1e-2         # SOE cut-off
STEPS = 50000        # Adam iterations
NQ = 64              # nodes for the exact chemical of the tests (128 for d = 1000)
SEED = 42

# MC-fPINN only
N_POINTS = 512       # collocation points per iteration
N_T = 8              # time samples per point for I^alpha
N_Z = 8              # space samples per time sample for (-Lap)^gamma (even)
N_C = 4              # time samples per point for I_t[G]
N_CONV = 4           # antithetic pairs for the chemical

# output folder (the runs of the paper are in results/ and mcfpinn/results/)
OUTDIR = "new_results"

if METHOD == "mcfpinn":
    outdir = os.path.join(OUTDIR, "mcfpinn")
    cfg = Config(
        dim=DIM, test=TEST, alpha=ALPHA, gamma=GAMMA, kappa=KAPPA,
        steps=STEPS, seed=SEED, outdir=outdir)
    samples = Samples(N_POINTS, N_T, N_Z, N_C, N_CONV)
    run_mcfpinn(cfg, samples)
elif TEST == "benchmark":
    cfg = Config(
        dim=DIM, alpha=ALPHA, gamma=GAMMA, delta=DELTA,
        steps=STEPS, seed=SEED, outdir=OUTDIR, script="benchmark")
    run_benchmark(cfg)
else:
    if DIM == 2 and TEST == "free":
        script = "d2_reference"
    else:
        script = "keller_segel"
    cfg = Config(
        dim=DIM, test=TEST, alpha=ALPHA, gamma=GAMMA, kappa=KAPPA, delta=DELTA,
        steps=STEPS, nq=NQ, seed=SEED, outdir=OUTDIR, script=script)
    run_keller_segel(cfg)
