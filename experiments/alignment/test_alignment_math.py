#!/usr/bin/env python3
"""Deterministic algebra tests for both directions of angular LR alignment."""

from __future__ import annotations

import math
import random

from alignment_math import (
    reconstructed_angle_muonh,
    reconstructed_angle_muonwd,
    solve_muonh_lr,
    solve_muonwd_lr,
)


def main() -> None:
    rng = random.Random(20260721)
    worst_h = 0.0
    worst_wd = 0.0
    cases = 20_000
    for _ in range(cases):
        cosine = rng.uniform(-0.9999, 0.9999)
        weight_norm = 10 ** rng.uniform(-2, 3)
        update_norm = 10 ** rng.uniform(-2, 3)
        inner = cosine * weight_norm * update_norm
        weight_decay = rng.choice((0.0, 0.01, 0.05, 0.1))

        source_h = 10 ** rng.uniform(-8, math.log10(0.5))
        angle_h = reconstructed_angle_muonh(source_h, cosine)
        h = solve_muonh_lr(angle_h, cosine)
        actual_h = reconstructed_angle_muonh(h.applied_lr, cosine)
        worst_h = max(worst_h, abs(actual_h - angle_h), abs(h.applied_lr - source_h))

        radial_scale = weight_decay * weight_norm + abs(update_norm * cosine)
        safe_upper = min(0.5, 0.5 * weight_norm / max(radial_scale, 1e-30))
        source_wd = safe_upper * 10 ** rng.uniform(-7, 0)
        angle_wd = reconstructed_angle_muonwd(
            source_wd,
            weight_norm,
            update_norm,
            inner,
            weight_decay,
        )
        wd = solve_muonwd_lr(angle_wd, weight_norm, update_norm, inner, weight_decay)
        actual_wd = reconstructed_angle_muonwd(
            wd.applied_lr,
            weight_norm,
            update_norm,
            inner,
            weight_decay,
        )
        worst_wd = max(
            worst_wd,
            abs(actual_wd - angle_wd),
            abs(wd.applied_lr - source_wd) / max(source_wd, 1e-30),
        )

    assert solve_muonh_lr(0.0, 0.25).applied_lr == 0.0
    assert solve_muonwd_lr(0.0, 2.0, 3.0, 0.5, 0.05).applied_lr == 0.0
    try:
        solve_muonh_lr(0.35, -0.9999)
    except ValueError:
        pass
    else:
        raise AssertionError("infeasible MuonH target should fail fast")
    assert worst_h < 2e-12, worst_h
    assert worst_wd < 2e-8, worst_wd
    print(
        f"alignment math passed: cases={cases} "
        f"worst_muonh_rad={worst_h:.3e} worst_muonwd_rad={worst_wd:.3e}"
    )


if __name__ == "__main__":
    main()
