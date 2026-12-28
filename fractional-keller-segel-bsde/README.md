# A deep BSDE method for time- and space-fractional Keller–Segel equations in high dimensions

Code for the paper by Weihua Deng, Sidra Abid Kayani, Yongtao Shi, Fan Wang and Zizhuo Wang
(Lanzhou University), submitted to *CSIAM Transactions on Applied Mathematics*.

## Problem

We solve the time- and space-fractional Keller–Segel equation

```math
\partial_t P = -D_t^{1-\alpha}\big[(-\Delta)^\gamma P\big] - \nabla\cdot(\kappa P\,\nabla c) + f,
\qquad \mu c - \Delta c = P,
```

in dimensions up to $d = 1000$, where $P$ is the cell density, $c$ the chemical concentration,
$0<\alpha<1$ and $0<\gamma\le 1$.

## Method

1. The memory in time is replaced by a sum of exponentials (SOE), which gives a few memory modes.
2. The fractional Laplacian is written as a diffusion plus jumps, and the solution is given by a BSDE with jumps.
3. One neural network is trained on the BSDE along random paths.

Details are in Section 3 of the paper.

## Usage

```
pip install -r requirements.txt
python tables.py       # tables of the paper
python figures.py      # figures of the paper
python run.py          # train a model (settings at the top of run.py)
```

## Citation

> W. Deng, S. A. Kayani, Y. Shi, F. Wang, Z. Wang, A deep BSDE method for time- and space-fractional Keller–Segel
> equations in high dimensions, *CSIAM Transactions on Applied Mathematics*, submitted, 2026.

```bibtex
@article{Deng2026FractionalKS,
  author  = {Deng, Weihua and Kayani, Sidra Abid and Shi, Yongtao and Wang, Fan and Wang, Zizhuo},
  title   = {A deep {BSDE} method for time- and space-fractional {K}eller--{S}egel equations in high dimensions},
  journal = {CSIAM Transactions on Applied Mathematics},
  year    = {2026},
  note    = {Submitted}
}
```

## License

MIT, see `LICENSE`.
