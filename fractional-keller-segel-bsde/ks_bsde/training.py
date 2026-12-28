# Training, Sec. 2.4
import copy
import math
import time

import torch

from .evaluation import value_at_T0, global_error
from .losses import losses
from .paths import sample_paths


# safeguards of the training
class Safeguards:
    def __init__(self, cfg, net, optimizer):
        self.cfg = cfg
        self.net = net
        self.optimizer = optimizer
        self.running_loss = None                  # running loss
        self.best_running_loss = float("inf")
        self.best_net = copy.deepcopy(net.state_dict())
        self.best_optimizer = copy.deepcopy(optimizer.state_dict())
        self.best_step = 0
        self.lr_scale = 1.0
        self.skipped_in_row = 0

    def is_outlier(self, step, loss_value):
        if not math.isfinite(loss_value):
            return True
        if self.running_loss is None or step <= self.cfg.guard_start:
            return False
        return loss_value > self.cfg.spike_factor * self.running_loss

    def skip(self, step):
        self.skipped_in_row += 1
        if self.skipped_in_row >= self.cfg.max_skip:
            self.rollback(step, f"{self.cfg.max_skip} skipped iterations in a row")

    def rollback(self, step, reason):
        self.net.load_state_dict(self.best_net)
        self.optimizer.load_state_dict(self.best_optimizer)
        self.lr_scale *= 0.5
        if math.isfinite(self.best_running_loss):
            self.running_loss = self.best_running_loss
        else:
            self.running_loss = None
        self.skipped_in_row = 0
        message = f"  {step:6d} | {reason}: back to iteration {self.best_step}, learning rate x{self.lr_scale:g}"
        print(message, flush=True)

    def after_update(self, step, loss_value):
        cfg = self.cfg
        if self.running_loss is None:
            self.running_loss = loss_value
        else:
            self.running_loss = 0.98 * self.running_loss + 0.02 * loss_value
        if step >= cfg.guard_start and step % cfg.checkpoint_every == 0:
            if self.running_loss < self.best_running_loss:
                self.best_running_loss = self.running_loss
                self.best_net = copy.deepcopy(self.net.state_dict())
                self.best_optimizer = copy.deepcopy(self.optimizer.state_dict())
                self.best_step = step
            elif self.running_loss > cfg.collapse_factor * self.best_running_loss:
                self.rollback(step, f"running loss above {cfg.collapse_factor:g} times its best value")

    # use the stored parameters if their running loss is lower
    def use_best_if_lower(self):
        if self.running_loss is None or not math.isfinite(self.best_running_loss):
            return
        if self.running_loss <= self.best_running_loss:
            return
        self.net.load_state_dict(self.best_net)
        print(f"\n  final model: stored parameters of iteration {self.best_step}")


class TrainResult:
    pass


# cosine learning rate
def learning_rate(cfg, step, lr_scale):
    angle = math.pi * min(step, cfg.steps) / cfg.steps
    return cfg.lr_min + 0.5 * (cfg.lr0 * lr_scale - cfg.lr_min) * (1 + math.cos(angle))


# P_ref is used only for the printed error
def train(cfg, problem, net, P_ref, monitor=None, ref_label="exact"):
    params = list(net.parameters())
    n_params = 0
    for p in params:
        n_params += p.numel()
    print(f"  network parameters: {n_params:,}")
    optimizer = torch.optim.Adam(params, lr=cfg.lr0)

    # P(T, 0) every 50 iterations
    result = TrainResult()
    result.steps = []
    result.P_T0 = []
    start_time = time.time()
    guard = Safeguards(cfg, net, optimizer)

    print(f"\n[Adam] {cfg.steps} iterations, learning rate {cfg.lr0:g} (cosine)")
    print(f"  {'iter':>6} | {'L_o':>9} {'L_b':>10} | {'P(T,0)':>9} {'check':>9} {ref_label:>9} {'rel err':>9} {'e_L2':>9}")
    print("-" * 90)
    for step in range(1, cfg.steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(cfg, step, guard.lr_scale)
        optimizer.zero_grad()

        paths = sample_paths(cfg, cfg.n_paths, cfg.n_steps)
        loss_o, loss_b = losses(cfg, problem, net, paths)
        loss = loss_o + loss_b
        loss_value = loss.item()
        if guard.is_outlier(step, loss_value):
            guard.skip(step)
            continue

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
        if not torch.isfinite(grad_norm):
            optimizer.zero_grad()
            guard.skip(step)
            continue
        guard.skipped_in_row = 0
        optimizer.step()

        weights_finite = True
        for p in params:
            if not torch.isfinite(p).all():
                weights_finite = False
                break
        if not weights_finite:
            guard.rollback(step, "non-finite weights")
            continue
        guard.after_update(step, loss_value)

        if step % 50 == 0 or step == 1:
            P, _ = value_at_T0(cfg, problem, net)
            result.steps.append(step)
            result.P_T0.append(P)
        if step % 500 == 0 or step == 1 or (step <= 1000 and step % 50 == 0):
            P, P_check = value_at_T0(cfg, problem, net, with_check=True)
            rel = abs(P - P_ref) / abs(P_ref)
            e_L2 = global_error(cfg, problem, net, monitor=monitor)
            value_o = loss_o.item()
            value_b = loss_b.item()
            line = f"  {step:6d} | {value_o:9.3e} {value_b:10.3e} | {P:9.6f} {P_check:9.6f}"
            print(line + f" {P_ref:9.6f} {rel:9.3e} {e_L2:9.3e}", flush=True)

    guard.use_best_if_lower()
    P, P_check = value_at_T0(cfg, problem, net, with_check=True)
    result.final_P_T0 = P
    result.final_check = P_check
    result.final_rel_error = abs(P - P_ref) / abs(P_ref)
    result.final_global_l2 = global_error(cfg, problem, net, 16384, monitor=monitor)
    result.wall_time = time.time() - start_time
    result.n_params = int(n_params)
    return result
