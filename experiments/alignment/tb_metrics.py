"""TensorBoard metrics for the Track-3 Adam/AdamH/Muon/MuonH comparison.

Only measurements produced by the live training run are written. Derived plots and
cross-run summaries are intentionally kept outside TensorBoard.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter


def cross_entropy_with_centered_logit_regularization(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_reg_weight: float,
    ignore_index: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return summed token loss plus detached CE/regularizer/count statistics."""
    vocab_size = logits.size(-1)
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    valid_mask = flat_targets.ne(ignore_index)

    ce_loss_sum = F.cross_entropy(
        flat_logits,
        flat_targets,
        ignore_index=ignore_index,
        reduction="sum",
    )
    # correction=0 is the vocabulary mean squared centered logit. For the standard
    # CE arm this is detached diagnostics only, so its backward graph is exactly CE.
    if float(logit_reg_weight) == 0.0:
        with torch.no_grad():
            centered_mse_per_token = torch.var(flat_logits.float(), dim=-1, correction=0)
            centered_logit_sum = centered_mse_per_token[valid_mask].sum()
    else:
        centered_mse_per_token = torch.var(flat_logits.float(), dim=-1, correction=0)
        centered_logit_sum = centered_mse_per_token[valid_mask].sum()
    valid_count = valid_mask.sum().to(dtype=torch.float32)
    total_loss_sum = (
        ce_loss_sum
        if float(logit_reg_weight) == 0.0
        else ce_loss_sum + float(logit_reg_weight) * centered_logit_sum
    )
    metrics = torch.stack((
        ce_loss_sum.detach().float(),
        centered_logit_sum.detach().float(),
        valid_count.detach(),
    ))
    return total_loss_sum, metrics


def _norm_and_rms(tensors: list[torch.Tensor]) -> tuple[float, float]:
    sq_sum = torch.zeros((), device="cuda", dtype=torch.float64)
    numel = 0
    for tensor in tensors:
        value = tensor.detach().float()
        sq_sum += value.square().sum(dtype=torch.float64)
        numel += value.numel()
    norm = sq_sum.sqrt().item()
    return norm, norm / math.sqrt(max(numel, 1))


def _cosine(xs: list[torch.Tensor], ys: list[torch.Tensor]) -> float:
    if not xs or not ys:
        raise ValueError("cosine requires at least one tensor pair")
    dot = torch.zeros((), device=xs[0].device, dtype=torch.float64)
    x2 = torch.zeros_like(dot)
    y2 = torch.zeros_like(dot)
    for x, y in zip(xs, ys, strict=True):
        xf = x.detach().float()
        yf = y.detach().float()
        dot += (xf * yf).sum(dtype=torch.float64)
        x2 += xf.square().sum(dtype=torch.float64)
        y2 += yf.square().sum(dtype=torch.float64)
    denom = (x2 * y2).sqrt().clamp_min(1e-30)
    return (dot / denom).item()


def weight_step_angle_from_cosine(cosine: float) -> float:
    """Convert a measured weight-step cosine to an angular step in radians."""
    value = float(cosine)
    if not math.isfinite(value):
        return float("nan")
    return math.acos(max(-1.0, min(1.0, value)))


def _weight_step_cosine_and_angle(
    before_tensors: list[torch.Tensor],
    after_tensors: list[torch.Tensor],
) -> tuple[float, float]:
    """Measure cos(W_t, W_{t+1}) and its angle using a stable atan2 form.

    The tensors in each list are interpreted as one concatenated vector.  The
    angle is computed from the tangential and radial components of W_{t+1}
    relative to W_t, matching the effective-angle definition used by the
    Muon/MuonH alignment experiment.  This is more accurate than acos(cosine)
    when the optimizer step is small and the cosine is extremely close to one.
    """
    if not before_tensors or not after_tensors:
        raise ValueError("weight-step geometry requires at least one tensor pair")
    dot = torch.zeros((), device=before_tensors[0].device, dtype=torch.float64)
    before_sq = torch.zeros_like(dot)
    after_sq = torch.zeros_like(dot)
    before_values: list[torch.Tensor] = []
    after_values: list[torch.Tensor] = []
    for before, after in zip(before_tensors, after_tensors, strict=True):
        before_value = before.detach().float()
        after_value = after.detach().float()
        before_values.append(before_value)
        after_values.append(after_value)
        dot += (before_value * after_value).sum(dtype=torch.float64)
        before_sq += before_value.square().sum(dtype=torch.float64)
        after_sq += after_value.square().sum(dtype=torch.float64)

    if before_sq.item() <= 0 or after_sq.item() <= 0:
        return float("nan"), float("nan")
    radial_coefficient = dot / before_sq
    tangential_sq = torch.zeros_like(dot)
    for before_value, after_value in zip(before_values, after_values, strict=True):
        tangential = after_value - radial_coefficient.to(before_value.dtype) * before_value
        tangential_sq += tangential.square().sum(dtype=torch.float64)
    radial_component = dot / before_sq.sqrt()
    tangential_norm = tangential_sq.clamp_min(0).sqrt()
    angle = torch.atan2(tangential_norm, radial_component).item()
    cosine = (dot / (before_sq * after_sq).sqrt().clamp_min(1e-30)).clamp(-1, 1).item()
    return cosine, angle


@torch.no_grad()
def initialize_shared_nonzero_parameters(model: torch.nn.Module, seed: int) -> None:
    """Apply the MuonH nonzero initialization with a recipe-local deterministic RNG.

    A dedicated generator makes the result independent of how many temporary models a
    source snapshot constructed before the comparison model. This lets the Muon,
    Muon+WD, and MuonH arms start from bit-identical parameters.
    """
    params = list(model.named_parameters())
    if not params:
        return
    generator = torch.Generator(device=params[0][1].device)
    generator.manual_seed(int(seed) + 0x4D554F4E)
    for name, param in params:
        public_name = name.removeprefix("_orig_mod.")
        value = param.data
        if public_name.endswith("weight"):
            if "embed" in public_name:
                value.normal_(generator=generator)
            else:
                value.normal_(
                    std=0.33**0.5 / value.size(-1) ** 0.5,
                    generator=generator,
                )
        elif public_name.endswith("bias"):
            value.zero_()
        elif public_name.endswith("gains"):
            value.normal_(mean=1, std=0, generator=generator)
        else:
            raise ValueError(f"Uninitialized parameter: {name}")
        if public_name.endswith(".attn.proj.weight"):
            value.mul_(1.25)
        elif public_name.endswith(".mlp.proj.weight"):
            value.mul_(3.0)
        elif public_name.endswith(".mlp.fc.weight"):
            value.mul_(1.5)


def _matrix_family(name: str) -> str | None:
    public_name = name.removeprefix("_orig_mod.")
    suffixes = {
        ".attn.q.weight": "q",
        ".attn.k.weight": "k",
        ".attn.v.weight": "v",
        ".attn.proj.weight": "o",
        ".mlp.fc.weight": "fc1",
        ".mlp.proj.weight": "fc2",
    }
    return next((family for suffix, family in suffixes.items() if public_name.endswith(suffix)), None)


def _alpha_tag(alpha: float) -> str:
    return f"{alpha:g}"


def _parameter_group(name: str) -> str:
    public_name = name.removeprefix("_orig_mod.")
    if public_name == "embed.weight":
        return "embedding"
    if public_name == "proj.weight":
        return "lm_head"
    if ".attn." in public_name:
        return "attention"
    if ".mlp." in public_name:
        return "mlp"
    if ".norm" in public_name or public_name.startswith("norm"):
        return "layernorm"
    return "other"


class TBMetrics:
    def __init__(self, variant: str):
        self.variant = variant
        self.rank = dist.get_rank()
        self.diag_interval = int(os.environ.get("TB_DIAG_INTERVAL", "25"))
        self.flush_interval = int(os.environ.get("TB_FLUSH_INTERVAL", "25"))
        self.log_optimizer_cosine = os.environ.get("TB_LOG_OPTIMIZER_COSINE", "1") != "0"
        # Scale-invariance probes run dozens of extra forwards and are therefore
        # opt-in. A positive interval explicitly enables them.
        self.scale_inv_interval = int(os.environ.get("TB_SCALE_INV_INTERVAL", "0"))
        self.scale_inv_alphas = tuple(
            float(value)
            for value in os.environ.get(
                "TB_SCALE_INV_ALPHAS",
                "0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.8,1,2,3,4,5,10,20,50,100",
            ).split(",")
            if value.strip()
        )
        self.scale_inv_sequences_per_rank = int(os.environ.get("TB_SCALE_INV_SEQUENCES_PER_RANK", "8"))
        self.writer: SummaryWriter | None = None
        self.model = None
        self.all_named: list[tuple[str, torch.nn.Parameter]] = []
        self.matrix_named: list[tuple[str, torch.nn.Parameter]] = []
        self.initial_matrix_norms: dict[str, float] = {}
        self.initial_matrix_total_norm = 0.0
        self.before_params: list[torch.Tensor] | None = None
        self.cosine_before_params: list[torch.Tensor] | None = None
        self.optimizer_group_by_param: dict[int, dict] = {}
        self.optimizer_by_param: dict[int, torch.optim.Optimizer] = {}
        self.step_started_at: float | None = None
        self.train_loss = float("nan")
        self.ce_loss = float("nan")
        self.centered_logit_loss = float("nan")
        self.centered_logit_rms = float("nan")
        self.logit_reg_weight = float(os.environ.get("CENTERED_LOGIT_REG_WEIGHT", "0"))
        self.nonfinite_grad_count = float("nan")

    def initialize(self, model, optimizers, train_steps: int, batch_size: int) -> None:
        self.model = model
        self.all_named = list(model.named_parameters())
        self.matrix_named = [
            (name, param)
            for name, param in model.blocks.named_parameters()
            if param.ndim >= 2
        ]
        self.initial_matrix_norms = {
            name: param.detach().float().norm().item()
            for name, param in self.matrix_named
        }
        self.initial_matrix_total_norm = math.sqrt(
            sum(value * value for value in self.initial_matrix_norms.values())
        )
        self.optimizer_group_by_param = {
            id(param): group
            for optimizer in optimizers
            for group in optimizer.param_groups
            for param in group["params"]
        }
        self.optimizer_by_param = {
            id(param): optimizer
            for optimizer in optimizers
            for group in optimizer.param_groups
            for param in group["params"]
        }
        if self.rank != 0:
            return

        root = Path(os.environ.get(
            "TB_LOG_ROOT",
            "outputs/tensorboard",
        ))
        run_name = os.environ.get("TB_RUN_NAME", f"{self.variant}-seed{os.environ.get('TRACK3_SEED', '0')}")
        log_dir = root / run_name
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(log_dir=str(log_dir))
        config = {
            "variant": self.variant,
            "seed": int(os.environ.get("TRACK3_SEED", "0")),
            "train_steps": train_steps,
            "batch_size_tokens": batch_size,
            "world_size": dist.get_world_size(),
            "diag_interval": self.diag_interval,
            "log_optimizer_cosine": self.log_optimizer_cosine,
            "scale_inv_interval": self.scale_inv_interval,
            "scale_inv_alphas": self.scale_inv_alphas,
            "scale_inv_sequences_per_rank": self.scale_inv_sequences_per_rank,
            "centered_logit_reg_weight": self.logit_reg_weight,
            "comparison_env": {
                name: os.environ[name]
                for name in (
                    "TRACK3_OPTIMIZER",
                    "TRACK3_SHARED_NONZERO_INIT",
                    "TRACK3_MUON_LR",
                    "TRACK3_MUON_MATRIX_WEIGHT_DECAY",
                    "TRACK3_MUON_MOMENTUM",
                    "TRACK3_MUONH_LR",
                    "TRACK3_MUONH_MOMENTUM",
                    "TRACK3_MUONH_SCHEDULE",
                    "TRACK3_MUONH_WARMUP_STEPS",
                    "TRACK3_MUONH_REFERENCE_COMMIT",
                    "TRACK3_AUX_EMBED_LR",
                    "TRACK3_AUX_HEAD_LR",
                    "TRACK3_AUX_SCALAR_LR",
                    "TRACK3_AUX_WEIGHT_DECAY",
                    "TRACK3_AUX_COOLDOWN_FRAC",
                    "TRACK3_COOLDOWN_FRAC",
                    "TRACK3_MUONH_AUX_COOLDOWN_FRAC",
                    "TRACK3_MUONH_MATRIX_COOLDOWN_FRAC",
                    "TRACK3_FINAL_SCHEDULE_STEPS",
                    "TRACK3_FINAL_LR_POWER",
                    "TRACK3_ADAM_EMBED_POWER_C",
                    "TRACK3_ADAM_PROJ_POWER_C",
                    "TRACK3_ADAM_OTHER_POWER_C",
                    "TRACK3_MUON_POWER_C",
                    "ALIGNMENT_MODE",
                    "ALIGNMENT_TRAIN_STEPS",
                    "ALIGNMENT_STOP_AFTER",
                    "ALIGNMENT_TARGET_FILE",
                    "ALIGNMENT_INIT_PROFILE",
                    "ALIGNMENT_MUONWD_LR",
                    "ALIGNMENT_MUONWD_WEIGHT_DECAY",
                    "ALIGNMENT_MUONWD_COOLDOWN_FRAC",
                    "ALIGNMENT_MUONH_LR",
                    "ALIGNMENT_MUONH_COOLDOWN_FRAC",
                    "ALIGNMENT_MATRIX_MOMENTUM",
                    "ALIGNMENT_AUX_EMBED_LR",
                    "ALIGNMENT_AUX_HEAD_LR",
                    "ALIGNMENT_AUX_SCALAR_LR",
                    "ALIGNMENT_AUX_WEIGHT_DECAY",
                    "ALIGNMENT_AUX_COOLDOWN_FRAC",
                    "ALIGNMENT_ADAM_BETA1",
                    "ALIGNMENT_ADAM_BETA2",
                    "ALIGNMENT_ADAM_EPS",
                )
                if name in os.environ
            },
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(),
            "script": os.path.abspath(os.environ.get("TB_SOURCE_SCRIPT", "")),
            "note": "Official Track-3 optimizer snapshot with live TensorBoard instrumentation",
        }
        self.writer.add_text("config/json", json.dumps(config, indent=2, sort_keys=True), 0)
        self.writer.add_scalar("run/world_size", dist.get_world_size(), 0)
        self.writer.add_scalar("world-size", dist.get_world_size(), 0)
        self.writer.add_scalar("num_devices", dist.get_world_size(), 0)
        self.writer.add_scalar("batch-size", batch_size, 0)
        self.writer.add_scalar("geometry/initial_matrix_total_norm", self.initial_matrix_total_norm, 0)
        for name, param in self.all_named:
            if param.ndim >= 2:
                public_name = name.removeprefix("_orig_mod.")
                self.writer.add_scalar(f"params/shape/d_out/{public_name}", param.shape[-2], 0)
                self.writer.add_scalar(f"params/shape/d_in/{public_name}", param.shape[-1], 0)
        self._log_param_metrics(0)
        self.writer.flush()

    def step_start(self) -> None:
        torch.cuda.synchronize()
        self.step_started_at = time.perf_counter()

    def before_step(
        self,
        step: int,
        train_loss_sum: torch.Tensor,
        loss_metric_sums: torch.Tensor | None = None,
    ) -> None:
        reduced_loss = train_loss_sum.detach().float().clone()
        dist.all_reduce(reduced_loss, op=dist.ReduceOp.SUM)
        batch_size = int(os.environ.get("TB_BATCH_SIZE", str(8 * 64 * 1024)))
        self.train_loss = reduced_loss.item() / batch_size
        if loss_metric_sums is not None:
            reduced_metrics = loss_metric_sums.detach().float().clone()
            dist.all_reduce(reduced_metrics, op=dist.ReduceOp.SUM)
            ce_sum, centered_sum, valid_count = reduced_metrics.tolist()
            valid_count = max(valid_count, 1.0)
            self.ce_loss = ce_sum / valid_count
            self.centered_logit_loss = centered_sum / valid_count
            self.centered_logit_rms = math.sqrt(max(self.centered_logit_loss, 0.0) + 1e-12)

        diagnostics_due = step % self.diag_interval == 0 or step == 1
        snapshot = None
        if diagnostics_due or self.log_optimizer_cosine:
            snapshot = [param.detach().clone() for _, param in self.matrix_named]
        self.before_params = snapshot if diagnostics_due else None
        self.cosine_before_params = snapshot if self.log_optimizer_cosine else None

        if diagnostics_due and self.rank == 0:
            self.nonfinite_grad_count = float(sum(
                torch.count_nonzero(~torch.isfinite(param.grad)).item()
                for _, param in self.all_named
                if param.grad is not None
            ))

        if self.rank != 0 or self.writer is None:
            return
        if self.log_optimizer_cosine:
            matrix_params = [param for _, param in self.matrix_named]
            matrix_grads = [param.grad for param in matrix_params]
            self._log_family_cosines(
                "raw_grad",
                matrix_grads,
                matrix_params,
                step,
            )
        if not diagnostics_due:
            return
        self._log_param_grad_groups(step)
        all_params = [param for param in self.model.parameters()]
        all_grads = [param.grad for param in all_params if param.grad is not None]
        matrix_params = [param for _, param in self.matrix_named]
        matrix_grads = [param.grad for param in matrix_params]
        param_norm, param_rms = _norm_and_rms(all_params)
        grad_norm, grad_rms = _norm_and_rms(all_grads)
        matrix_param_norm, matrix_param_rms = _norm_and_rms(matrix_params)
        matrix_grad_norm, matrix_grad_rms = _norm_and_rms(matrix_grads)
        self.writer.add_scalar("global/param_norm", param_norm, step)
        self.writer.add_scalar("global/param_rms", param_rms, step)
        self.writer.add_scalar("global/grad_norm", grad_norm, step)
        self.writer.add_scalar("global/grad_rms", grad_rms, step)
        self.writer.add_scalar("params-norm", param_norm, step)
        self.writer.add_scalar("params/norm/total", param_norm, step)
        self.writer.add_scalar("params-rms-norm", param_rms, step)
        self.writer.add_scalar("grad-norm", grad_norm, step)
        self.writer.add_scalar("grad/norm/total", grad_norm, step)
        self.writer.add_scalar("grad-rms-norm", grad_rms, step)
        self.writer.add_scalar(
            "num-zeros",
            sum(torch.count_nonzero(param.grad == 0).item() for _, param in self.all_named if param.grad is not None),
            step,
        )
        self.writer.add_scalar("matrix/param_norm", matrix_param_norm, step)
        self.writer.add_scalar("matrix/param_rms", matrix_param_rms, step)
        self.writer.add_scalar("matrix/grad_norm", matrix_grad_norm, step)
        self.writer.add_scalar("matrix/grad_rms", matrix_grad_rms, step)
        self.writer.add_scalar("matrix/grad_param_cosine", _cosine(matrix_grads, matrix_params), step)
        for name, param in self.all_named:
            public_name = name.removeprefix("_orig_mod.")
            value = param.detach().float()
            value_norm = value.norm().item()
            self.writer.add_scalar(f"params/norm/{public_name}", value_norm, step)
            if param.grad is not None:
                grad_value = param.grad.detach().float()
                grad_value_norm = grad_value.norm().item()
                self.writer.add_scalar(f"grad/norm/{public_name}", grad_value_norm, step)
                self.writer.add_scalar(
                    f"grad-rms/{public_name}",
                    grad_value_norm / math.sqrt(max(grad_value.numel(), 1)),
                    step,
                )

    def after_step(self, step: int, optimizers, batch_size: int) -> None:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.step_started_at if self.step_started_at is not None else float("nan")
        tokens_seen = step * batch_size
        if self.rank == 0 and self.writer is not None:
            self.writer.add_scalar("train/loss", self.train_loss, step)
            self.writer.add_scalar("train/perplexity", math.exp(min(self.train_loss, 20.0)), step)
            self.writer.add_scalar("lm loss", self.train_loss, step)
            self.writer.add_scalar("lm loss vs tokens", self.train_loss, tokens_seen)
            self.writer.add_scalar("loss/ce", self.ce_loss, step)
            self.writer.add_scalar("loss/centered_logit", self.centered_logit_loss, step)
            self.writer.add_scalar("loss/total", self.train_loss, step)
            self.writer.add_scalar("logits/centered_rms", self.centered_logit_rms, step)
            self.writer.add_scalar("ce_loss", self.ce_loss, step)
            self.writer.add_scalar("centered_logit_loss", self.centered_logit_loss, step)
            self.writer.add_scalar("centered_logit_rms", self.centered_logit_rms, step)
            self.writer.add_scalar("total_loss", self.train_loss, step)
            self.writer.add_scalar("train/tokens_seen", tokens_seen, step)
            self.writer.add_scalar("time/step_ms", elapsed * 1000, step)
            self.writer.add_scalar("iteration-time", elapsed * 1000, step)
            self.writer.add_scalar("throughput/tokens_per_second", batch_size / elapsed, step)
            self.writer.add_scalar("throughput/tokens_per_second_per_gpu", batch_size / elapsed / dist.get_world_size(), step)
            self.writer.add_scalar("throughput/duration", elapsed, step)
            self.writer.add_scalar("throughput/total_tokens", batch_size, step)
            self.writer.add_scalar("batch-size", batch_size, step)
            self.writer.add_scalar("world-size", dist.get_world_size(), step)
            self.writer.add_scalar("train/skipped_steps", 0, step)
            self.writer.add_scalar("memory/allocated_gib", torch.cuda.memory_allocated() / 2**30, step)
            self.writer.add_scalar("memory/reserved_gib", torch.cuda.memory_reserved() / 2**30, step)
            mem_stats = torch.cuda.memory_stats()
            self.writer.add_scalar("mem-reserved-bytes", mem_stats["reserved_bytes.all.current"], step)
            self.writer.add_scalar("mem-allocated-bytes", mem_stats["allocated_bytes.all.current"], step)
            self.writer.add_scalar("mem-max-allocated-bytes", mem_stats["allocated_bytes.all.peak"], step)
            self.writer.add_scalar("mem-allocated-count", mem_stats["allocation.all.current"], step)
            for opt_idx, optimizer in enumerate(optimizers):
                for group_idx, group in enumerate(optimizer.param_groups):
                    self.writer.add_scalar(f"lr/optimizer{opt_idx}_group{group_idx}", group["lr"], step)
                    if "tb_name" in group:
                        self.writer.add_scalar(f"lr/{group['tb_name']}", group["lr"], step)
            if optimizers and optimizers[0].param_groups:
                self.writer.add_scalar("learning-rate", optimizers[0].param_groups[0]["lr"], step)
                self.writer.add_scalar("learning-rate vs tokens", optimizers[0].param_groups[0]["lr"], tokens_seen)
            if len(optimizers) > 1 and optimizers[1].param_groups:
                self.writer.add_scalar("update-learning-rate", optimizers[1].param_groups[0]["lr"], step)
                self.writer.add_scalar("update-learning-rate vs tokens", optimizers[1].param_groups[0]["lr"], tokens_seen)

        if self.cosine_before_params is not None:
            self._log_momentum_grad_cosines(step, self.cosine_before_params)
            u_geometry = self._log_pre_projection_u_geometry(step, self.cosine_before_params)
            solver_geometry = self._gather_alignment_solver_geometry(step)
            after_params = [param for _, param in self.matrix_named]
            if self.rank == 0 and self.writer is not None:
                self._log_weight_step_geometry(
                    step,
                    self.cosine_before_params,
                    after_params,
                    u_geometry,
                    solver_geometry,
                )
            descent_directions = []
            for (_, param), before, after in zip(
                self.matrix_named,
                self.cosine_before_params,
                after_params,
                strict=True,
            ):
                group = self.optimizer_group_by_param[id(param)]
                decay = 1.0 - float(group["lr"]) * float(group.get("weight_decay", 0.0))
                descent_directions.append(before.float() * decay - after.detach().float())
            if self.rank == 0 and self.writer is not None:
                self._log_family_cosines(
                    "effective_step",
                    descent_directions,
                    self.cosine_before_params,
                    step,
                )
            self.cosine_before_params = None

        if self.before_params is not None:
            after_params = [param for _, param in self.matrix_named]
            updates = [after.detach().float() - before.float() for after, before in zip(after_params, self.before_params, strict=True)]
            if self.rank == 0 and self.writer is not None:
                update_norm, update_rms = _norm_and_rms(updates)
                matrix_norm, _ = _norm_and_rms(after_params)
                self.writer.add_scalar("matrix/update_norm", update_norm, step)
                self.writer.add_scalar("matrix/update_rms", update_rms, step)
                self.writer.add_scalar("matrix/update_to_param", update_norm / max(matrix_norm, 1e-30), step)
                self.writer.add_scalar("matrix/update_param_cosine", _cosine(updates, self.before_params), step)
                self.writer.add_scalar("update-norm", update_norm, step)
                self.writer.add_scalar("update-norm vs tokens", update_norm, tokens_seen)
                self.writer.add_scalar("update-rms-norm", update_rms, step)
                for (name, _), update, before in zip(self.matrix_named, updates, self.before_params, strict=True):
                    public_name = name.removeprefix("_orig_mod.")
                    update_value = update.detach().float()
                    update_value_norm = update_value.norm().item()
                    before_norm = before.detach().float().norm().item()
                    self.writer.add_scalar(f"update-norm/{public_name}", update_value_norm, step)
                    self.writer.add_scalar(
                        f"update-rms/{public_name}",
                        update_value_norm / math.sqrt(max(update_value.numel(), 1)),
                        step,
                    )
                    self.writer.add_scalar(f"weight-delta-norm/{public_name}", update_value_norm, step)
                    self.writer.add_scalar(
                        f"weight-delta-rel-norm/{public_name}",
                        update_value_norm / max(before_norm, 1e-30),
                        step,
                    )
                self._log_param_metrics(step)
                nonfinite_param_count = float(sum(
                    torch.count_nonzero(~torch.isfinite(param)).item()
                    for _, param in self.all_named
                ))
                nonfinite_loss_count = float(not math.isfinite(self.train_loss))
                self.writer.add_scalar("grad/nonfinite_count", self.nonfinite_grad_count, step)
                self.writer.add_scalar("params/nonfinite_count", nonfinite_param_count, step)
                self.writer.add_scalar("loss/nonfinite_count", nonfinite_loss_count, step)
                self.writer.add_scalar(
                    "train/nan_count",
                    self.nonfinite_grad_count + nonfinite_param_count + nonfinite_loss_count,
                    step,
                )
            self.before_params = None

        if self.rank == 0 and self.writer is not None and step % self.flush_interval == 0:
            self.writer.flush()

    def _log_param_grad_groups(self, step: int) -> None:
        if self.writer is None:
            return
        grouped: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {
            "embedding": [],
            "lm_head": [],
            "attention": [],
            "mlp": [],
            "layernorm": [],
            "other": [],
        }
        all_pairs = []
        for name, param in self.all_named:
            if param.grad is None:
                continue
            pair = (param.detach(), param.grad.detach())
            grouped[_parameter_group(name)].append(pair)
            all_pairs.append(pair)
        grouped["embedding_lm_head"] = grouped["embedding"] + grouped["lm_head"]
        grouped["global"] = all_pairs

        for group, pairs in grouped.items():
            if not pairs:
                continue
            params = [param for param, _ in pairs]
            grads = [grad for _, grad in pairs]
            param_norm, _ = _norm_and_rms(params)
            grad_norm, _ = _norm_and_rms(grads)
            cosine = _cosine(params, grads)
            self.writer.add_scalar(f"cosine/param_grad/{group}", cosine, step)
            self.writer.add_scalar(f"params/norm_group/{group}", param_norm, step)
            self.writer.add_scalar(f"grad/norm_group/{group}", grad_norm, step)
            self.writer.add_scalar(f"{group}_param_grad_cosine", cosine, step)
            self.writer.add_scalar(f"{group}_param_norm", param_norm, step)
            self.writer.add_scalar(f"{group}_grad_norm", grad_norm, step)

    def _log_family_cosines(
        self,
        kind: str,
        directions: list[torch.Tensor],
        params: list[torch.Tensor],
        step: int,
        aliases: tuple[str, ...] = (),
    ) -> None:
        if self.writer is None:
            return
        kinds = (kind, *aliases)
        global_cosine = _cosine(directions, params)
        for output_kind in kinds:
            self.writer.add_scalar(f"cosine/{output_kind}/global", global_cosine, step)
        for family in ("q", "k", "v", "o", "fc1", "fc2"):
            pairs = [
                (direction, param)
                for (name, _), direction, param in zip(
                    self.matrix_named,
                    directions,
                    params,
                    strict=True,
                )
                if _matrix_family(name) == family
            ]
            if pairs:
                family_directions, family_params = zip(*pairs, strict=True)
                family_cosine = _cosine(list(family_directions), list(family_params))
                for output_kind in kinds:
                    self.writer.add_scalar(
                        f"cosine/{output_kind}/{family}",
                        family_cosine,
                        step,
                    )

    def _log_weight_step_geometry(
        self,
        step: int,
        before_params: list[torch.Tensor],
        after_params: list[torch.Tensor],
        u_geometry: dict[str, tuple[float, float, float, float]],
        solver_geometry: dict[str, tuple[float, ...]] | None = None,
    ) -> None:
        """Log actual movement and eta_eff_phi for one optimizer step.

        Each geometry tuple is (inner, u_norm, weight_norm, cosine(W, u)).
        eta_eff_phi = tan(actual_angle) / ||u||_F follows the definition used
        by MUON_MUONH_EFFECTIVE_LR_ALIGNMENT.md.
        """
        if self.writer is None:
            return

        groups: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {"global": []}
        groups.update({family: [] for family in ("q", "k", "v", "o", "fc1", "fc2")})
        for (name, _), before, after in zip(
            self.matrix_named,
            before_params,
            after_params,
            strict=True,
        ):
            pair = (before, after)
            groups["global"].append(pair)
            family = _matrix_family(name)
            if family is not None:
                groups[family].append(pair)

        for group, pairs in groups.items():
            if not pairs:
                continue
            before, after = zip(*pairs, strict=True)
            cosine, angle = _weight_step_cosine_and_angle(list(before), list(after))
            output_groups = ("global", "matrix") if group == "global" else (group,)
            for output_group in output_groups:
                self.writer.add_scalar(f"weight-step-cosine/{output_group}", cosine, step)
                self.writer.add_scalar(f"effective-lr/angular/{output_group}", angle, step)
                self.writer.add_scalar(
                    f"effective-lr/angular-deg/{output_group}",
                    math.degrees(angle),
                    step,
                )
                geometry = u_geometry.get(output_group)
                if geometry is not None:
                    _, u_norm, _, _ = geometry
                    eta_eff_phi = math.tan(angle) / u_norm if u_norm > 0 else float("nan")
                    self.writer.add_scalar(
                        f"effective-lr/eta_eff_phi/{output_group}",
                        eta_eff_phi,
                        step,
                    )

        # Per-matrix angle and eta_eff_phi are alignment-critical and therefore
        # deliberately logged every optimizer step, independently of diag_interval.
        for (name, _), before, after in zip(
            self.matrix_named,
            before_params,
            after_params,
            strict=True,
        ):
            public_name = name.removeprefix("_orig_mod.")
            cosine, angle = _weight_step_cosine_and_angle([before], [after])
            self.writer.add_scalar(f"weight-step-cosine/{public_name}", cosine, step)
            self.writer.add_scalar(f"effective-lr/angular/{public_name}", angle, step)
            self.writer.add_scalar(
                f"effective-lr/angular-deg/{public_name}",
                math.degrees(angle),
                step,
            )
            geometry = u_geometry.get(public_name)
            eta_eff_phi = float("nan")
            if geometry is not None:
                _, u_norm, _, _ = geometry
                if u_norm > 0:
                    eta_eff_phi = math.tan(angle) / u_norm
                self.writer.add_scalar(
                    f"effective-lr/eta_eff_phi/{public_name}",
                    eta_eff_phi,
                    step,
                )

            # Exact aliases from the layerwise Muon/MuonH alignment document.
            self.writer.add_scalar(
                f"layer_effective_lr_angle/rad_per_step/{public_name}",
                angle,
                step,
            )
            self.writer.add_scalar(
                f"layer_effective_lr_angle/deg_per_step/{public_name}",
                math.degrees(angle),
                step,
            )
            self.writer.add_scalar(
                f"layer_eta_eff_phi/value/{public_name}",
                eta_eff_phi,
                step,
            )

            if solver_geometry is not None and public_name in solver_geometry:
                (
                    target_angle,
                    target_tangent,
                    numerator,
                    denominator,
                    analytical_lr,
                    applied_lr,
                    radial_component,
                    weight_norm,
                    update_norm,
                    inner,
                    update_cosine,
                    weight_decay,
                    predicted_actual_angle,
                    predicted_abs_error,
                    refinement_iterations,
                    bracket_low_angle,
                    bracket_high_angle,
                    bracket_angle_gap,
                ) = solver_geometry[public_name]
                target_eta = target_tangent / update_norm if update_norm > 0 else float("nan")
                angle_error = angle - target_angle
                self.writer.add_scalar(
                    f"layer_inverse_lr/target_rad_per_step/{public_name}",
                    target_angle,
                    step,
                )
                self.writer.add_scalar(
                    f"layer_inverse_lr/target_deg_per_step/{public_name}",
                    math.degrees(target_angle),
                    step,
                )
                self.writer.add_scalar(
                    f"layer_inverse_lr/target_eta_eff_phi/{public_name}",
                    target_eta,
                    step,
                )
                self.writer.add_scalar(f"layer_inverse_lr/numerator/{public_name}", numerator, step)
                self.writer.add_scalar(f"layer_inverse_lr/denominator/{public_name}", denominator, step)
                self.writer.add_scalar(f"layer_inverse_lr/inferred_lr/{public_name}", analytical_lr, step)
                self.writer.add_scalar(f"layer_inverse_lr/analytical_lr/{public_name}", analytical_lr, step)
                self.writer.add_scalar(f"layer_inverse_lr/applied_lr/{public_name}", applied_lr, step)
                self.writer.add_scalar(
                    f"quantization_refinement/lr_delta/{public_name}",
                    applied_lr - analytical_lr,
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/lr_ratio/{public_name}",
                    applied_lr / analytical_lr if analytical_lr != 0 else float("nan"),
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/predicted_actual_angle_rad/{public_name}",
                    predicted_actual_angle,
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/predicted_abs_error_rad/{public_name}",
                    predicted_abs_error,
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/iterations/{public_name}",
                    refinement_iterations,
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/bracket_low_angle_rad/{public_name}",
                    bracket_low_angle,
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/bracket_high_angle_rad/{public_name}",
                    bracket_high_angle,
                    step,
                )
                self.writer.add_scalar(
                    f"quantization_refinement/bracket_angle_gap_rad/{public_name}",
                    bracket_angle_gap,
                    step,
                )
                self.writer.add_scalar(
                    f"layer_inverse_lr/radial_component/{public_name}",
                    radial_component,
                    step,
                )
                self.writer.add_scalar(f"layer_inverse_lr/weight_fro_norm/{public_name}", weight_norm, step)
                self.writer.add_scalar(f"layer_inverse_lr/update_fro_norm/{public_name}", update_norm, step)
                self.writer.add_scalar(f"layer_inverse_lr/weight_update_inner/{public_name}", inner, step)
                self.writer.add_scalar(
                    f"layer_inverse_lr/weight_update_cosine/{public_name}",
                    update_cosine,
                    step,
                )
                self.writer.add_scalar(f"layer_inverse_lr/weight_decay/{public_name}", weight_decay, step)
                self.writer.add_scalar(
                    f"alignment_verification/actual_angle_rad/{public_name}",
                    angle,
                    step,
                )
                self.writer.add_scalar(
                    f"alignment_verification/target_angle_rad/{public_name}",
                    target_angle,
                    step,
                )
                self.writer.add_scalar(
                    f"alignment_verification/angle_error_rad/{public_name}",
                    angle_error,
                    step,
                )
                self.writer.add_scalar(
                    f"alignment_verification/abs_angle_error_rad/{public_name}",
                    abs(angle_error),
                    step,
                )
                self.writer.add_scalar(
                    f"alignment_verification/actual_eta_eff_phi/{public_name}",
                    eta_eff_phi,
                    step,
                )
                self.writer.add_scalar(
                    f"alignment_verification/target_eta_eff_phi/{public_name}",
                    target_eta,
                    step,
                )

    def _log_momentum_grad_cosines(
        self,
        step: int,
        before_params: list[torch.Tensor],
    ) -> None:
        families = ("q", "k", "v", "o", "fc1", "fc2", "global")
        family_index = {family: index for index, family in enumerate(families)}
        packed = torch.zeros((len(families), 3), dtype=torch.float64, device="cuda")

        for (name, param), before in zip(self.matrix_named, before_params, strict=True):
            optimizer = self.optimizer_by_param[id(param)]
            state = optimizer.state.get(param, {})
            direction = None
            if "momentum" in state:
                group = self.optimizer_group_by_param[id(param)]
                direction = param.grad.detach().float().lerp(
                    state["momentum"].detach().float(),
                    float(group["mu"]),
                )
            elif "exp_avg" in state and self.rank == 0:
                # Bias correction is a positive scalar and therefore does not change cosine.
                direction = state["exp_avg"].detach().float()
            if direction is None:
                continue

            family = _matrix_family(name)
            if family is None:
                continue
            parameter = before.detach().float()
            values = torch.stack((
                (direction * parameter).sum(dtype=torch.float64),
                direction.square().sum(dtype=torch.float64),
                parameter.square().sum(dtype=torch.float64),
            ))
            packed[family_index[family]] += values
            packed[family_index["global"]] += values

        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        if self.rank != 0 or self.writer is None:
            return
        for family, values in zip(families, packed.tolist(), strict=True):
            dot, direction_sq, parameter_sq = values
            denominator = math.sqrt(max(direction_sq * parameter_sq, 1e-30))
            self.writer.add_scalar(
                f"cosine/momentum_grad/{family}",
                dot / denominator,
                step,
            )
            self.writer.add_scalar(
                f"cosine/grad/{family}",
                dot / denominator,
                step,
            )

    def _gather_alignment_solver_geometry(
        self,
        step: int,
    ) -> dict[str, tuple[float, ...]]:
        """Gather rank-sharded inverse-solver scalars without moving full tensors."""

        field_count = 18
        packed = torch.zeros(
            (len(self.matrix_named), field_count + 1),
            dtype=torch.float64,
            device="cuda",
        )
        for index, (_, param) in enumerate(self.matrix_named):
            optimizer = self.optimizer_by_param[id(param)]
            state = optimizer.state.get(param, {})
            values = state.pop("_tb_alignment_meta", None)
            if values is None:
                continue
            if len(values) != field_count:
                raise RuntimeError(f"invalid alignment metadata width: {len(values)}")
            packed[index, :field_count] = torch.tensor(values, dtype=torch.float64, device="cuda")
            packed[index, field_count] = 1.0

        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        rows = packed.tolist()
        any_rows = any(row[field_count] != 0 for row in rows)
        if not any_rows:
            return {}

        result: dict[str, tuple[float, ...]] = {}
        missing_count = 0
        duplicate_count = 0
        nonfinite_count = 0
        for (name, _), row in zip(self.matrix_named, rows, strict=True):
            public_name = name.removeprefix("_orig_mod.")
            count = row[field_count]
            if count == 0:
                missing_count += 1
                continue
            if count != 1:
                duplicate_count += 1
                continue
            values = tuple(float(value) for value in row[:field_count])
            nonfinite_count += sum(not math.isfinite(value) for value in values)
            result[public_name] = values

        if self.rank == 0 and self.writer is not None:
            self.writer.add_scalar("alignment_solver/missing_count", missing_count, step)
            self.writer.add_scalar("alignment_solver/duplicate_count", duplicate_count, step)
            self.writer.add_scalar("alignment_solver/nonfinite_count", nonfinite_count, step)
        if missing_count or duplicate_count or nonfinite_count:
            raise RuntimeError(
                "invalid gathered alignment metadata: "
                f"missing={missing_count} duplicate={duplicate_count} nonfinite={nonfinite_count}"
            )
        return result

    def _log_pre_projection_u_geometry(
        self,
        step: int,
        before_params: list[torch.Tensor],
    ) -> dict[str, tuple[float, float, float, float]]:
        """Gather sharded pre-projection u geometry for every hidden matrix.

        Muon/MuonH compute one parameter per rank and only that rank owns the
        corresponding optimizer state.  A row-wise all-reduce reconstructs the
        full 72-matrix table on every rank without gathering full update tensors.
        """
        packed = torch.zeros((len(self.matrix_named), 4), dtype=torch.float64, device="cuda")

        for index, ((name, param), before) in enumerate(
            zip(self.matrix_named, before_params, strict=True)
        ):
            optimizer = self.optimizer_by_param[id(param)]
            group = self.optimizer_group_by_param[id(param)]
            state = optimizer.state.get(param, {})
            captured = state.pop("_tb_pre_projection_u", None)
            direction = None
            if captured is not None:
                # Muon/MuonH state is rank-sharded. AdamH is replicated, so count rank 0 once.
                if "exp_avg" not in state or self.rank == 0:
                    direction = captured.detach().float()
            elif "exp_avg" in state and "exp_avg_sq" in state and self.rank == 0:
                beta1, beta2 = group["betas"]
                state_step = state["step"]
                state_step = int(state_step.item()) if torch.is_tensor(state_step) else int(state_step)
                bias_correction1 = 1.0 - float(beta1) ** state_step
                bias_correction2 = 1.0 - float(beta2) ** state_step
                exp_avg = state["exp_avg"].detach().float() / bias_correction1
                exp_avg_sq = state["exp_avg_sq"].detach().float() / bias_correction2
                direction = exp_avg / (exp_avg_sq.sqrt() + float(group["eps"]))
            if direction is None:
                continue

            parameter = before.detach().float()
            values = torch.stack((
                (direction * parameter).sum(dtype=torch.float64),
                direction.square().sum(dtype=torch.float64),
                parameter.square().sum(dtype=torch.float64),
                torch.ones((), dtype=torch.float64, device=parameter.device),
            ))
            packed[index] += values

        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        rows = packed.tolist()
        geometry: dict[str, tuple[float, float, float, float]] = {}
        scope_sums: dict[str, list[float]] = {
            scope: [0.0, 0.0, 0.0]
            for scope in ("q", "k", "v", "o", "fc1", "fc2", "global")
        }
        missing_count = 0
        nonfinite_count = 0
        for (name, _), values in zip(self.matrix_named, rows, strict=True):
            inner, u_sq, weight_sq, count = values
            public_name = name.removeprefix("_orig_mod.")
            if count != 1.0:
                missing_count += 1
                continue
            if not all(math.isfinite(value) for value in (inner, u_sq, weight_sq)):
                nonfinite_count += 1
            u_norm = math.sqrt(max(u_sq, 0.0))
            weight_norm = math.sqrt(max(weight_sq, 0.0))
            denominator = max(u_norm * weight_norm, 1e-30)
            cosine = inner / denominator
            geometry[public_name] = (inner, u_norm, weight_norm, cosine)
            family = _matrix_family(name)
            if family is not None:
                for index, value in enumerate((inner, u_sq, weight_sq)):
                    scope_sums[family][index] += value
            for index, value in enumerate((inner, u_sq, weight_sq)):
                scope_sums["global"][index] += value

        for scope, (inner, u_sq, weight_sq) in scope_sums.items():
            u_norm = math.sqrt(max(u_sq, 0.0))
            weight_norm = math.sqrt(max(weight_sq, 0.0))
            cosine = inner / max(u_norm * weight_norm, 1e-30)
            geometry[scope] = (inner, u_norm, weight_norm, cosine)
        geometry["matrix"] = geometry["global"]

        if self.rank == 0 and self.writer is not None:
            self.writer.add_scalar("alignment/missing_u_count", missing_count, step)
            self.writer.add_scalar("alignment/nonfinite_u_count", nonfinite_count, step)
            for scope, (inner, u_norm, weight_norm, cosine) in geometry.items():
                self.writer.add_scalar(f"cosine/u/{scope}", cosine, step)
                self.writer.add_scalar(f"cosine/pre_projection_u/{scope}", cosine, step)
                self.writer.add_scalar(f"effective-lr/u_fro_norm/{scope}", u_norm, step)
                self.writer.add_scalar(f"alignment/weight_fro_norm/{scope}", weight_norm, step)
                self.writer.add_scalar(f"alignment/weight_update_inner/{scope}", inner, step)
                self.writer.add_scalar(f"alignment/weight_update_cosine/{scope}", cosine, step)

            for name, _ in self.matrix_named:
                public_name = name.removeprefix("_orig_mod.")
                values = geometry.get(public_name)
                if values is None:
                    continue
                inner, u_norm, weight_norm, cosine = values
                self.writer.add_scalar(
                    f"layer_update_fro_norm/muon_after_u/{public_name}",
                    u_norm,
                    step,
                )
                self.writer.add_scalar(
                    f"layer_update_fro_norm/weight_before_update/{public_name}",
                    weight_norm,
                    step,
                )
                self.writer.add_scalar(
                    f"layer_cosine/orthogonal_grad_vs_weight/{public_name}",
                    cosine,
                    step,
                )
                self.writer.add_scalar(
                    f"alignment/weight_update_inner/{public_name}",
                    inner,
                    step,
                )

        return geometry

    @torch.no_grad()
    def maybe_log_scale_inv(
        self,
        step: int,
        val_inputs: torch.Tensor,
        val_targets: torch.Tensor,
    ) -> None:
        if self.scale_inv_interval <= 0 or step % self.scale_inv_interval != 0:
            return
        sequence_count = min(self.scale_inv_sequences_per_rank, len(val_inputs))
        if sequence_count <= 0:
            return
        inputs = val_inputs[:sequence_count]
        targets = val_targets[:sequence_count]
        was_training = self.model.training
        self.model.eval()

        def evaluate() -> float:
            output = self.model(inputs, targets)
            loss = output[0] if isinstance(output, tuple) else output
            loss = loss.detach().float()
            dist.all_reduce(loss, op=dist.ReduceOp.SUM)
            return loss.item() / (targets.numel() * dist.get_world_size())

        baseline = evaluate()
        scopes = {
            "matrix": [param for _, param in self.matrix_named],
            "all": [param for param in self.model.parameters()],
        }
        for scope, params in scopes.items():
            backups = [param.detach().clone() for param in params]
            try:
                for alpha in self.scale_inv_alphas:
                    if alpha == 1.0:
                        loss = baseline
                    else:
                        for param, original in zip(params, backups, strict=True):
                            param.copy_(original * alpha)
                        loss = evaluate()
                    if self.rank == 0 and self.writer is not None:
                        tag = _alpha_tag(alpha)
                        self.writer.add_scalar(f"scale_inv/{scope}/alpha{tag}", loss, step)
                        self.writer.add_scalar(
                            f"scale_inv/{scope}/ratio_alpha{tag}",
                            loss / max(baseline, 1e-30),
                            step,
                        )
            finally:
                for param, original in zip(params, backups, strict=True):
                    param.copy_(original)
        if was_training:
            self.model.train()
        if self.rank == 0 and self.writer is not None:
            self.writer.flush()

    def _log_param_metrics(self, step: int) -> None:
        if self.writer is None:
            return
        ratios = []
        for name, param in self.matrix_named:
            current = param.detach().float().norm().item()
            initial = self.initial_matrix_norms[name]
            ratio = current / max(initial, 1e-30)
            ratios.append(ratio)
            self.writer.add_scalar(f"matrix_norm_ratio/{name}", ratio, step)
        matrix_norm, _ = _norm_and_rms([param for _, param in self.matrix_named])
        self.writer.add_scalar("geometry/matrix_total_norm", matrix_norm, step)
        self.writer.add_scalar("geometry/matrix_total_norm_ratio", matrix_norm / self.initial_matrix_total_norm, step)
        self.writer.add_scalar("geometry/per_matrix_norm_ratio_mean", sum(ratios) / len(ratios), step)
        self.writer.add_scalar("geometry/per_matrix_norm_drift_max_abs", max(abs(x - 1.0) for x in ratios), step)

    def log_validation(self, step: int, val_loss: torch.Tensor, training_time: float) -> None:
        if self.rank != 0 or self.writer is None:
            return
        value = val_loss.item()
        perplexity = math.exp(min(value, 20.0))
        batch_size = int(os.environ.get("TB_BATCH_SIZE", str(8 * 64 * 1024)))
        tokens_seen = step * batch_size
        self.writer.add_scalar("validation/loss", value, step)
        self.writer.add_scalar("validation/perplexity", perplexity, step)
        self.writer.add_scalar("val/loss", value, step)
        self.writer.add_scalar("val/perplexity", perplexity, step)
        self.writer.add_scalar("lm loss validation", value, step)
        self.writer.add_scalar("lm loss validation ppl", perplexity, step)
        self.writer.add_scalar("lm loss validation vs tokens", value, tokens_seen)
        self.writer.add_scalar("lm loss validation ppl vs tokens", perplexity, tokens_seen)
        self.writer.add_scalar("time/cumulative_train_seconds", training_time, step)
        self.writer.flush()

    def close(self) -> None:
        if self.rank == 0 and self.writer is not None:
            self.writer.flush()
            self.writer.close()
