"""
train_gpt_simple.py

This file descends from the [NanoGPT speedrun](https://github.com/KellerJordan/modded-nanogpt).
It was prepared as a simplified version of the speedrun for use in neural net optimization research.
"""

import math
import os
import sys
import json
with open(sys.argv[0]) as f:
    code = f.read() # read the code of this file ASAP, for logging
import uuid
import time
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.optim import AdamW
import torch.nn.functional as F
import torch.distributed as dist
from tb_metrics import (
    TBMetrics,
    cross_entropy_with_centered_logit_regularization,
    initialize_shared_nonzero_parameters,
)
from checkpointing import CheckpointManager, sha256_text
from alignment_math import solve_muonh_lr, solve_muonwd_lr


########################################
#              Dataloader              #
########################################

def _load_data_shard(file: Path):
    header = torch.from_file(str(file), False, 256, dtype=torch.int32) # header is 256 int32
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    num_tokens = int(header[2]) # number of tokens (claimed)
    with file.open("rb", buffering=0) as f:
        tokens = torch.empty(num_tokens, dtype=torch.uint16, pin_memory=True)
        f.seek(256 * 4)
        nbytes = f.readinto(tokens.numpy()) # avoid bytes->array copy
        assert nbytes == 2 * num_tokens, "number of tokens read does not match header"
    return tokens

def _data_shard_num_tokens(file: Path) -> int:
    header = torch.from_file(str(file), False, 256, dtype=torch.int32)
    assert header[0] == 20240520, "magic number mismatch in the data .bin file"
    assert header[1] == 1, "unsupported version"
    return int(header[2])

def distributed_data_generator(filename_pattern: str, batch_size: int, seq_len=1024, start_step=0, target_device="cuda"):
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    files = sorted(Path.cwd().glob(filename_pattern))
    assert files, f"no data shards match {filename_pattern!r}"
    assert batch_size % world_size == 0
    assert int(start_step) == start_step and start_step >= 0
    local_batch_size = batch_size // world_size

    remaining_steps = int(start_step)
    for file_index, file in enumerate(files):
        steps_in_file = max((_data_shard_num_tokens(file) - 2) // batch_size, 0)
        if remaining_steps < steps_in_file:
            tokens = _load_data_shard(file)
            pos = remaining_steps * batch_size
            file_iter = iter(files[file_index + 1:])
            break
        remaining_steps -= steps_in_file
    else:
        raise RuntimeError(f"data exhausted before resume step {start_step}")

    while True:
        if pos + batch_size + 1 >= len(tokens):
            tokens, pos = _load_data_shard(next(file_iter)), 0
        buf = tokens[pos + rank * local_batch_size:][:local_batch_size + 1]
        inputs = buf[:-1].to(device=target_device, dtype=torch.int32, non_blocking=True)
        targets = buf[1:].to(device=target_device, dtype=torch.int64, non_blocking=True)
        pos += batch_size
        yield inputs.view(-1, seq_len), targets.view(-1, seq_len)


########################################
#             Architecture             #
########################################

def norm(x: Tensor):
    return F.rms_norm(x, (x.size(-1),))

class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gains = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (norm(x.float()) * self.gains).type_as(x)

class Linear(nn.Linear):
    def __init__(self, in_features, out_features):
        super().__init__(in_features, out_features, bias=True)

    def forward(self, x):
        return F.linear(x, self.weight.type_as(x), self.bias.type_as(x))

class Rotary(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        # half-truncate RoPE (w/ base freq tuning)
        angular_freq = (1 / 1024) ** torch.linspace(0, 1, steps=dim//4, dtype=torch.float32)
        self.register_buffer("angular_freq", torch.cat([angular_freq, angular_freq.new_zeros(dim//4)]))

    def forward(self, x_BTHD: Tensor):
        pos = torch.arange(x_BTHD.size(1), dtype=torch.float32, device=x_BTHD.device)
        theta = torch.outer(pos, self.angular_freq)[None, :, None, :]
        cos, sin = theta.cos(), theta.sin()
        x1, x2 = x_BTHD.to(dtype=torch.float32).chunk(2, dim=-1)
        y1 = x1 * cos + x2 * sin
        y2 = x1 * (-sin) + x2 * cos
        return torch.cat((y1, y2), 3).type_as(x_BTHD)

class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, head_dim=128):
        super().__init__()
        self.num_heads = dim // head_dim
        self.head_dim = head_dim
        hdim = self.num_heads * self.head_dim
        self.q = Linear(dim, hdim)
        self.k = Linear(dim, hdim)
        self.v = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)
        self.rotary = Rotary(head_dim)

    def forward(self, x: Tensor):
        B, T = x.size(0), x.size(1)
        q = self.q(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k(x).view(B, T, self.num_heads, self.head_dim)
        v = self.v(x).view(B, T, self.num_heads, self.head_dim)
        q, k = norm(q), norm(k)
        q, k = self.rotary(q), self.rotary(k)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), scale=0.12, is_causal=True).transpose(1, 2)
        y = y.contiguous().view(B, T, self.num_heads * self.head_dim)
        y = self.proj(y)
        return y

class MLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        hdim = 4 * dim
        self.fc = Linear(dim, hdim)
        self.proj = Linear(hdim, dim)

    def forward(self, x: Tensor):
        x = self.fc(x)
        x = x.relu().square()
        x = self.proj(x)
        return x

class Block(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = CausalSelfAttention(dim)
        self.mlp = MLP(dim)
        self.norm1 = RMSNorm(dim)
        self.norm2 = RMSNorm(dim)

    def forward(self, x: Tensor):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class GPT(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, model_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, model_dim).bfloat16()
        self.blocks = nn.ModuleList([Block(model_dim) for _ in range(num_layers)])
        self.proj = Linear(model_dim, vocab_size)
        self.norm1 = RMSNorm(model_dim)
        self.norm2 = RMSNorm(model_dim)

    def forward(self, inputs: Tensor, targets: Tensor):
        x = self.norm1(self.embed(inputs))
        for block in self.blocks:
            x = block(x)
        logits = self.proj(self.norm2(x)).float()
        logits = 15 * logits * (logits.square() + 15**2).rsqrt()
        return cross_entropy_with_centered_logit_regularization(logits, targets, centered_logit_reg_weight)


########################################
#              Optimizer               #
########################################

def zeropower_via_newtonschulz5(G: Tensor) -> Tensor:
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations, not optimizing for wallclock speed
    a, b, c = 2, -1.5, 0.5
    for _ in range(12):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

@torch.compile
def muon_update(grad, momentum, mu=0.95, nesterov=True):
    momentum.lerp_(grad, 1 - mu)
    update = grad.lerp_(momentum, mu) if nesterov else momentum
    update = zeropower_via_newtonschulz5(update)
    update *= max(1, grad.size(-2) / grad.size(-1))**0.5
    return update

class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, weight_decay=0, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, weight_decay=weight_decay, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    state["_tb_pre_projection_u"] = update.detach()
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


def scale_invariant_update_(param: Tensor, update: Tensor, lr: float, eps: float = 1e-10) -> None:
    """Hyperball-constrained step: take a Muon-orthogonalised update of size lr * ||param||,
    then renormalise back onto the Frobenius sphere of the parameter's initial radius. Preserves
    ||param|| exactly across training; the invariant lets us drop weight decay on hidden
    matrices entirely (the constraint already prevents norm growth)."""
    p_norm = param.norm()
    u_norm = update.norm()
    new_param = param - lr * update * p_norm / torch.clamp(u_norm, min=eps)
    new_norm = torch.clamp(new_param.norm(), min=eps)
    param.copy_(new_param / new_norm * p_norm)


def stable_weight_step_angle(before: Tensor, after: Tensor) -> float:
    """Match TBMetrics' stable atan2 angle on the actually stored tensor dtype."""
    before_value = before.detach().float()
    after_value = after.detach().float()
    before_sq = before_value.square().sum(dtype=torch.float64)
    after_sq = after_value.square().sum(dtype=torch.float64)
    if before_sq.item() <= 0 or after_sq.item() <= 0:
        raise RuntimeError("cannot measure a weight-step angle for a zero-norm tensor")
    dot = (before_value * after_value).sum(dtype=torch.float64)
    radial_coefficient = dot / before_sq
    tangential = after_value - radial_coefficient.to(before_value.dtype) * before_value
    tangential_norm = tangential.square().sum(dtype=torch.float64).clamp_min(0).sqrt()
    radial_component = dot / before_sq.sqrt()
    return torch.atan2(tangential_norm, radial_component).item()


def quantized_step_candidate(
    parameter: Tensor,
    update: Tensor,
    lr: float,
    mode: str,
    weight_decay: float,
) -> tuple[Tensor, float]:
    """Simulate the exact BF16 in-place update and return its realised angle."""
    candidate = parameter.detach().clone()
    if mode == "muonh_matches_muonwd":
        scale_invariant_update_(candidate, update, lr)
    elif mode == "muonwd_matches_muonh":
        candidate.mul_(1 - lr * weight_decay)
        candidate.add_(update, alpha=-lr)
    else:
        raise ValueError(f"unsupported quantized alignment mode: {mode}")
    return candidate, stable_weight_step_angle(parameter, candidate)


def refine_quantized_lr(
    parameter: Tensor,
    update: Tensor,
    target_angle: float,
    analytical_lr: float,
    mode: str,
    weight_decay: float,
    iterations: int,
) -> tuple[float, Tensor, float, float, float]:
    """Refine the exact real-valued LR against the angle realised by BF16 storage."""
    if iterations <= 0:
        candidate, angle = quantized_step_candidate(
            parameter, update, analytical_lr, mode, weight_decay
        )
        return analytical_lr, candidate, angle, angle, angle
    if not math.isfinite(analytical_lr) or analytical_lr <= 0:
        raise RuntimeError(f"invalid analytical alignment LR: {analytical_lr}")

    evaluated: list[tuple[float, float, Tensor]] = []

    def evaluate(lr: float) -> float:
        candidate, angle = quantized_step_candidate(parameter, update, lr, mode, weight_decay)
        if not math.isfinite(angle):
            raise RuntimeError(f"non-finite quantized angle at lr={lr}")
        evaluated.append((abs(angle - target_angle), lr, candidate))
        return angle

    low = analytical_lr * 0.95
    high = analytical_lr * 1.05
    low_angle = evaluate(low)
    high_angle = evaluate(high)
    for _ in range(8):
        if low_angle <= target_angle <= high_angle:
            break
        if target_angle < low_angle:
            high, high_angle = low, low_angle
            low *= 0.5
            low_angle = evaluate(low)
        else:
            low, low_angle = high, high_angle
            high *= 2.0
            high_angle = evaluate(high)
    else:
        raise RuntimeError(
            "could not bracket target BF16 angle: "
            f"target={target_angle} low=({low},{low_angle}) high=({high},{high_angle})"
        )

    if high_angle < low_angle:
        raise RuntimeError(
            f"non-monotone BF16 angle bracket: low={low_angle} high={high_angle}"
        )
    for _ in range(iterations):
        midpoint = 0.5 * (low + high)
        midpoint_angle = evaluate(midpoint)
        if midpoint_angle < target_angle:
            low, low_angle = midpoint, midpoint_angle
        else:
            high, high_angle = midpoint, midpoint_angle

    _, best_lr, best_candidate = min(evaluated, key=lambda item: item[0])
    best_angle = stable_weight_step_angle(parameter, best_candidate)
    return best_lr, best_candidate, best_angle, low_angle, high_angle

class MuonH(torch.optim.Optimizer):
    """MuonH: same Newton-Schulz orthogonalised direction as Muon, applied via a Frobenius-
    norm-preserving hyperball projection. Used here for ALL hidden 2D weight matrices —
    q, k, v, mlp.fc, attn.proj, mlp.proj — under non-zero (Kaiming-derived) init."""
    def __init__(self, params, lr=0.014, mu=0.95):
        assert isinstance(params, list) and len(params) >= 1 and isinstance(params[0], torch.nn.Parameter)
        params = sorted(params, key=lambda x: x.size(), reverse=True)
        defaults = dict(lr=lr, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    state = self.state[p]
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    state["_tb_pre_projection_u"] = update.detach()
                    scale_invariant_update_(p, update, group["lr"])
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])


def load_alignment_targets(path: str, expected_names: list[str], train_steps: int) -> dict:
    target_path = Path(path)
    if not target_path.is_file():
        raise FileNotFoundError(f"alignment target file does not exist: {target_path}")
    payload = json.loads(target_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"unsupported target schema: {payload.get('schema_version')!r}")
    names = payload.get("parameter_names")
    rows = payload.get("target_radians")
    if not isinstance(names, list) or not isinstance(rows, list):
        raise ValueError("target file must contain parameter_names and target_radians lists")
    if set(names) != set(expected_names):
        missing = sorted(set(expected_names) - set(names))
        extra = sorted(set(names) - set(expected_names))
        raise ValueError(f"target parameter mismatch: missing={missing}, extra={extra}")
    if len(rows) != train_steps:
        raise ValueError(f"expected {train_steps} target rows, found {len(rows)}")
    name_to_column = {name: index for index, name in enumerate(names)}
    reordered_rows = []
    for step, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(names):
            raise ValueError(f"invalid target row {step}: expected {len(names)} values")
        reordered = [float(row[name_to_column[name]]) for name in expected_names]
        if not all(math.isfinite(value) and 0 <= value < math.pi / 2 for value in reordered):
            raise ValueError(f"target row {step} contains invalid angles")
        reordered_rows.append(reordered)
    return {
        "path": str(target_path),
        "sha256": sha256_text(target_path.read_text(encoding="utf-8")),
        "parameter_names": list(expected_names),
        "target_radians": reordered_rows,
        "source": payload.get("source", {}),
    }


class LayerwiseAlignedMuon(torch.optim.Optimizer):
    """Muon direction with an exact per-step, per-matrix angular LR solver."""

    def __init__(
        self,
        named_params,
        target_payload,
        mode: str,
        weight_decay=0.0,
        mu=0.95,
        quantization_aware=False,
        refinement_iterations=12,
    ):
        if mode not in ("muonh_matches_muonwd", "muonwd_matches_muonh"):
            raise ValueError(f"unknown layerwise alignment mode: {mode}")
        named_params = sorted(list(named_params), key=lambda item: item[1].size(), reverse=True)
        if not named_params:
            raise ValueError("layerwise alignment requires at least one matrix")
        params = [param for _, param in named_params]
        defaults = dict(lr=0.0, weight_decay=float(weight_decay), mu=float(mu))
        super().__init__(params, defaults)
        self.mode = mode
        self.name_by_id = {id(param): name for name, param in named_params}
        target_names = target_payload["parameter_names"]
        self.target_column = {name: index for index, name in enumerate(target_names)}
        self.target_radians = target_payload["target_radians"]
        self.quantization_aware = bool(quantization_aware)
        self.refinement_iterations = int(refinement_iterations)
        if set(self.name_by_id.values()) != set(self.target_column):
            raise ValueError("optimizer matrices do not match alignment target columns")
        self.target_step = None

    def set_target_step(self, step: int) -> None:
        if not 0 <= int(step) < len(self.target_radians):
            raise IndexError(f"alignment target step out of range: {step}")
        self.target_step = int(step)

    @torch.no_grad()
    def step(self):
        if self.target_step is None:
            raise RuntimeError("set_target_step(step) must be called before every aligned update")
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for group in self.param_groups:
            params = group["params"]
            params_pad = params + [torch.empty_like(params[-1])] * (world_size - len(params) % world_size)
            for base_i in range(0, len(params), world_size):
                if base_i + rank < len(params):
                    p = params[base_i + rank]
                    name = self.name_by_id[id(p)]
                    state = self.state[p]
                    if "momentum" not in state:
                        state["momentum"] = torch.zeros_like(p)
                    update = muon_update(p.grad, state["momentum"], mu=group["mu"])
                    state["_tb_pre_projection_u"] = update.detach()

                    parameter = p.detach().float()
                    direction = update.detach().float()
                    weight_norm = parameter.norm().item()
                    update_norm = direction.norm().item()
                    inner = (parameter * direction).sum(dtype=torch.float64).item()
                    cosine = inner / max(weight_norm * update_norm, 1e-30)
                    target = self.target_radians[self.target_step][self.target_column[name]]

                    if self.mode == "muonh_matches_muonwd":
                        solved = solve_muonh_lr(target, cosine)
                    else:
                        solved = solve_muonwd_lr(
                            target,
                            weight_norm,
                            update_norm,
                            inner,
                            group["weight_decay"],
                        )

                    analytical_lr = float(solved.applied_lr)
                    if self.quantization_aware:
                        (
                            applied_lr,
                            candidate,
                            predicted_actual_angle,
                            bracket_low_angle,
                            bracket_high_angle,
                        ) = refine_quantized_lr(
                            p,
                            update,
                            target,
                            analytical_lr,
                            self.mode,
                            float(group["weight_decay"]),
                            self.refinement_iterations,
                        )
                        p.copy_(candidate)
                    else:
                        applied_lr = analytical_lr
                        if self.mode == "muonh_matches_muonwd":
                            scale_invariant_update_(p, update, applied_lr)
                        else:
                            p.mul_(1 - applied_lr * group["weight_decay"])
                            p.add_(update, alpha=-applied_lr)
                        predicted_actual_angle = stable_weight_step_angle(parameter, p)
                        bracket_low_angle = predicted_actual_angle
                        bracket_high_angle = predicted_actual_angle

                    # Rank-sharded scalar evidence; TBMetrics reconstructs the 72 rows.
                    state["_tb_alignment_meta"] = (
                        float(target),
                        float(solved.tangent),
                        float(solved.numerator),
                        float(solved.denominator),
                        analytical_lr,
                        float(applied_lr),
                        float(solved.radial_component),
                        float(weight_norm),
                        float(update_norm),
                        float(inner),
                        float(cosine),
                        float(group["weight_decay"]),
                        float(predicted_actual_angle),
                        float(abs(predicted_actual_angle - target)),
                        float(self.refinement_iterations if self.quantization_aware else 0),
                        float(bracket_low_angle),
                        float(bracket_high_angle),
                        float(bracket_high_angle - bracket_low_angle),
                    )
                dist.all_gather(params_pad[base_i:base_i + world_size], params_pad[base_i + rank])
        self.target_step = None

########################################
#                Setup                 #
########################################

# torchrun sets these env variables
device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(device)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()
track3_seed = int(os.environ.get("TRACK3_SEED", "0"))
torch.manual_seed(track3_seed)
torch.cuda.manual_seed_all(track3_seed)
# this code can be run equivalently with 1, 2, 4, or 8 gpus.
assert 8 % dist.get_world_size() == 0

# logging setup
if dist.get_rank() == 0:
    os.makedirs("logs", exist_ok=True)
    logfile = f"logs/{uuid.uuid4()}.txt"
    print(logfile)
def print0(s, console=False, log=True):
    if dist.get_rank() == 0:
        if console:
            print(s)
        if log:
            with open(logfile, "a") as f:
                print(s, file=f)

# we begin by logging this file itself
print0(code)
print0("="*100)
print0(f"Running PyTorch {torch.version.__version__} compiled for CUDA {torch.version.cuda}")
print0("="*100)

val_tokens = 20 * 524288
batch_size = 8 * 64 * 1024
mbs = 64
train_loader = None  # initialized from the restored global step below
val_inputs, val_targets = next(distributed_data_generator("data/fineweb10B/fineweb_val_*.bin", val_tokens))

model = GPT(vocab_size=50304, num_layers=12, model_dim=768).cuda()
model.compile(dynamic=False)


########################################
#       Init & Optim Hyperparams       #
########################################

alignment_mode = os.environ.get("ALIGNMENT_MODE", "reference_muonwd").lower()
valid_alignment_modes = {
    "reference_muonwd",
    "reference_muonh",
    "muonh_matches_muonwd",
    "muonwd_matches_muonh",
}
if alignment_mode not in valid_alignment_modes:
    raise ValueError(f"unknown ALIGNMENT_MODE={alignment_mode!r}")
train_steps = int(os.environ.get("ALIGNMENT_TRAIN_STEPS", "100"))
run_steps = min(train_steps, int(os.environ.get("ALIGNMENT_STOP_AFTER", str(train_steps))))
if train_steps <= 0 or run_steps <= 0:
    raise ValueError(f"invalid train/run steps: {train_steps}/{run_steps}")
muon_lr = float(os.environ.get("ALIGNMENT_MUONWD_LR", "0.025"))
muonh_lr = float(os.environ.get("ALIGNMENT_MUONH_LR", "0.018"))
muon_weight_decay = float(os.environ.get("ALIGNMENT_MUONWD_WEIGHT_DECAY", "0.05"))
matrix_momentum = float(os.environ.get("ALIGNMENT_MATRIX_MOMENTUM", "0.95"))
quantization_aware = os.environ.get("ALIGNMENT_QUANTIZATION_AWARE", "0") == "1"
refinement_iterations = int(os.environ.get("ALIGNMENT_REFINEMENT_ITERATIONS", "12"))
if refinement_iterations < 0:
    raise ValueError(f"invalid ALIGNMENT_REFINEMENT_ITERATIONS={refinement_iterations}")

# The proof experiment deliberately uses one shared nonzero initialization.
# MuonH cannot leave a zero-radius sphere, so the record-36 zero projection
# initialization would make a bidirectional t=0 comparison undefined.
init_profile = os.environ.get("ALIGNMENT_INIT_PROFILE", "shared_nonzero")
if init_profile != "shared_nonzero":
    raise ValueError("alignment proof requires ALIGNMENT_INIT_PROFILE=shared_nonzero")
initialize_shared_nonzero_parameters(model, track3_seed)

# All four arms share exactly the same auxiliary AdamW recipe.
optimizer1 = AdamW([dict(params=[model.embed.weight],
                             lr=float(os.environ.get("ALIGNMENT_AUX_EMBED_LR", "0.910"))),
                    dict(params=[model.proj.weight],
                         lr=float(os.environ.get("ALIGNMENT_AUX_HEAD_LR", "0.0064"))),
                    dict(params=[p for p in model.parameters() if p.ndim < 2],
                         lr=float(os.environ.get("ALIGNMENT_AUX_SCALAR_LR", "0.0195")))],
                   betas=(float(os.environ.get("ALIGNMENT_ADAM_BETA1", "0.8")),
                          float(os.environ.get("ALIGNMENT_ADAM_BETA2", "0.95"))),
                   eps=float(os.environ.get("ALIGNMENT_ADAM_EPS", "1e-10")),
                   weight_decay=float(os.environ.get("ALIGNMENT_AUX_WEIGHT_DECAY", "0.001")),
                   fused=True)
matrix_named_params = [
    (name.removeprefix("_orig_mod."), param)
    for name, param in model.blocks.named_parameters()
    if param.ndim >= 2
]
matrix_names = [name for name, _ in matrix_named_params]
target_payload = None
target_file = os.environ.get("ALIGNMENT_TARGET_FILE", "")
if alignment_mode in ("muonh_matches_muonwd", "muonwd_matches_muonh"):
    if not target_file:
        raise ValueError(f"{alignment_mode} requires ALIGNMENT_TARGET_FILE")
    target_payload = load_alignment_targets(target_file, matrix_names, train_steps)

if alignment_mode == "reference_muonwd":
    optimizer2 = Muon(
        [param for _, param in matrix_named_params],
        lr=muon_lr,
        weight_decay=muon_weight_decay,
        mu=matrix_momentum,
    )
elif alignment_mode == "reference_muonh":
    optimizer2 = MuonH(
        [param for _, param in matrix_named_params],
        lr=muonh_lr,
        mu=matrix_momentum,
    )
elif alignment_mode == "muonh_matches_muonwd":
    optimizer2 = LayerwiseAlignedMuon(
        matrix_named_params,
        target_payload,
        mode=alignment_mode,
        weight_decay=0.0,
        mu=matrix_momentum,
        quantization_aware=quantization_aware,
        refinement_iterations=refinement_iterations,
    )
else:
    optimizer2 = LayerwiseAlignedMuon(
        matrix_named_params,
        target_payload,
        mode=alignment_mode,
        weight_decay=muon_weight_decay,
        mu=matrix_momentum,
        quantization_aware=quantization_aware,
        refinement_iterations=refinement_iterations,
    )
optimizers = [optimizer1, optimizer2]
assert set(p for opt in optimizers for group in opt.param_groups
           for p in group["params"]) == set(model.parameters())
for opt in optimizers:
    for group in opt.param_groups:
        group["initial_lr"] = group["lr"]

def _linear_cooldown_eta(step, cooldown_frac):
    progress = step / train_steps
    assert 0 <= progress < 1
    if progress < 1 - cooldown_frac:
        return 1.0
    return (1 - progress) / cooldown_frac

def set_hparams(step):
    aux_eta = _linear_cooldown_eta(
        step,
        float(os.environ.get("ALIGNMENT_AUX_COOLDOWN_FRAC", "0.85")),
    )
    for group in optimizer1.param_groups:
        group["lr"] = group["initial_lr"] * aux_eta

    if alignment_mode == "reference_muonwd":
        matrix_eta = _linear_cooldown_eta(
            step,
            float(os.environ.get("ALIGNMENT_MUONWD_COOLDOWN_FRAC", "0.7")),
        )
    elif alignment_mode == "reference_muonh":
        matrix_eta = _linear_cooldown_eta(
            step,
            float(os.environ.get("ALIGNMENT_MUONH_COOLDOWN_FRAC", "1.0")),
        )
    else:
        # The 72 target angle streams are the candidate's matrix LR schedule.
        return
    for group in optimizer2.param_groups:
        group["lr"] = group["initial_lr"] * matrix_eta


########################################
#        Training and Validation       #
########################################

for p in model.parameters():
    dist.broadcast(p.detach(), 0)
centered_logit_reg_weight = float(os.environ.get("CENTERED_LOGIT_REG_WEIGHT", "0"))
tb = TBMetrics(os.environ.get("TB_OPTIMIZER_LABEL", alignment_mode))
tb.initialize(model, optimizers, train_steps, batch_size)
os.environ["TB_BATCH_SIZE"] = str(batch_size)

resume_mode = os.environ.get("TRACK3_RESUME", "auto")
if resume_mode != "auto":
    raise ValueError(f"TRACK3_RESUME must be 'auto', got {resume_mode!r}")
checkpoint_interval = int(os.environ.get("CHECKPOINT_INTERVAL", "250"))
checkpoint_config = {
    "schema_version": 1,
    "trainer_sha256": sha256_text(code),
    "optimizer_label": os.environ.get("TB_OPTIMIZER_LABEL", alignment_mode),
    "alignment_mode": alignment_mode,
    "seed": track3_seed,
    "world_size": dist.get_world_size(),
    "train_steps": train_steps,
    "run_steps": run_steps,
    "batch_size_tokens": batch_size,
    "microbatch_sequences": mbs,
    "sequence_length": 1024,
    "data_pattern": "data/fineweb10B/fineweb_train_*.bin",
    "init_profile": init_profile,
    "shared_nonzero_init": True,
    "muonwd_lr": muon_lr,
    "muonwd_weight_decay": muon_weight_decay,
    "muonh_lr": muonh_lr,
    "matrix_momentum": matrix_momentum,
    "quantization_aware": quantization_aware,
    "refinement_iterations": refinement_iterations,
    "muonwd_cooldown_frac": float(os.environ.get("ALIGNMENT_MUONWD_COOLDOWN_FRAC", "0.7")),
    "muonh_cooldown_frac": float(os.environ.get("ALIGNMENT_MUONH_COOLDOWN_FRAC", "1.0")),
    "aux_embed_lr": float(os.environ.get("ALIGNMENT_AUX_EMBED_LR", "0.910")),
    "aux_head_lr": float(os.environ.get("ALIGNMENT_AUX_HEAD_LR", "0.0064")),
    "aux_scalar_lr": float(os.environ.get("ALIGNMENT_AUX_SCALAR_LR", "0.0195")),
    "aux_weight_decay": float(os.environ.get("ALIGNMENT_AUX_WEIGHT_DECAY", "0.001")),
    "aux_cooldown_frac": float(os.environ.get("ALIGNMENT_AUX_COOLDOWN_FRAC", "0.85")),
    "adam_beta1": float(os.environ.get("ALIGNMENT_ADAM_BETA1", "0.8")),
    "adam_beta2": float(os.environ.get("ALIGNMENT_ADAM_BETA2", "0.95")),
    "adam_eps": float(os.environ.get("ALIGNMENT_ADAM_EPS", "1e-10")),
    "target_file": target_payload["path"] if target_payload is not None else None,
    "target_sha256": target_payload["sha256"] if target_payload is not None else None,
    "checkpoint_interval": checkpoint_interval,
}
checkpoints = CheckpointManager(
    os.environ["CHECKPOINT_DIR"],
    checkpoint_interval,
    checkpoint_config,
)
resume = checkpoints.load(model, optimizers)
start_step = resume.completed_step
if start_step > run_steps:
    raise RuntimeError(f"checkpoint step {start_step} exceeds run horizon {run_steps}")
train_loader = distributed_data_generator(
    "data/fineweb10B/fineweb_train_*.bin",
    batch_size,
    start_step=start_step,
)
training_time = resume.training_time
skipped_steps = resume.skipped_steps
print0(
    f"[resume] mode={resume_mode} checkpoint={resume.checkpoint_token or 'none'} "
    f"start_step={start_step} checkpoint_interval={checkpoint_interval} "
    f"checkpoint_dir={checkpoints.directory} config={checkpoint_config}",
    console=True,
)
dist.barrier()
t0 = time.perf_counter()
for step in range(start_step, run_steps + 1):
    tb.maybe_log_scale_inv(step, val_inputs, val_targets)

    # --------------- VALIDATION SECTION -----------------
    if step == run_steps or step % 125 == 0:
        # stop the clock
        dist.barrier()
        training_time += time.perf_counter() - t0
        model.eval()
        val_loss = 0
        with torch.no_grad():
            assert len(val_inputs) % mbs == 0
            for i in range(len(val_inputs) // mbs):
                val_total_loss, _ = model(val_inputs[i*mbs:(i+1)*mbs], val_targets[i*mbs:(i+1)*mbs])
                val_loss += val_total_loss
        dist.all_reduce(val_loss, op=dist.ReduceOp.SUM)
        val_loss /= val_tokens
        print0(f"step:{step}/{train_steps} val_loss:{val_loss:.5f} train_time:{training_time:.3f}s"
               + f" step_avg:{1000*training_time/max(step, 1):.2f}ms", console=True)
        tb.log_validation(step, val_loss, training_time)
        model.train()
        # start the clock again
        dist.barrier()
        t0 = time.perf_counter()

    if step == run_steps:
        break

    # --------------- TRAINING SECTION -----------------
    tb.step_start()
    inputs, targets = next(train_loader)
    # accumulate across microbatches in case we are running with fewer than 8 gpus
    assert len(inputs) % mbs == 0
    train_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    train_loss_metric_sums = torch.zeros(3, device=device, dtype=torch.float32)
    for i in range(len(inputs) // mbs):
        micro_loss, micro_loss_metrics = model(inputs[i*mbs:(i+1)*mbs], targets[i*mbs:(i+1)*mbs])
        train_loss_sum.add_(micro_loss.detach().float())
        train_loss_metric_sums.add_(micro_loss_metrics)
        micro_loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
    tb.before_step(step + 1, train_loss_sum, train_loss_metric_sums)
    # set optimization hyperparameters and take a step
    set_hparams(step)
    if isinstance(optimizer2, LayerwiseAlignedMuon):
        optimizer2.set_target_step(step)
    for opt in optimizers:
        opt.step()
    tb.after_step(step + 1, optimizers, batch_size)
    model.zero_grad(set_to_none=True)
    completed_step = step + 1
    if checkpoints.should_save(completed_step, run_steps):
        checkpoint_training_time = training_time + (time.perf_counter() - t0)
        checkpoint_token = checkpoints.save(
            model,
            optimizers,
            completed_step=completed_step,
            training_time=checkpoint_training_time,
            skipped_steps=skipped_steps,
            tokens_per_step=batch_size,
        )
        print0(
            f"[checkpoint] committed={checkpoint_token} step={completed_step}",
            console=True,
        )
    approx_training_time = training_time + (time.perf_counter() - t0)
    print0(f"step:{step+1}/{train_steps} train_time:{approx_training_time:.3f}s"
           + f" step_avg:{1000*approx_training_time/(step + 1):.2f}ms", console=True, log=False)

tb.close()
dist.destroy_process_group()
