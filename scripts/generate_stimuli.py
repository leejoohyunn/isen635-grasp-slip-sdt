#!/usr/bin/env python
"""Generate slip / no-slip grasp-and-lift clips for the SDT experiment.

Each accepted rollout is rendered in all three viewing conditions from the same
physics:  default (agentview), wrist (eye-in-hand), overlay (agentview + contact markers).

Stimulus sets
-------------
``--sets`` independent sets (default 3, one per condition per participant; the
experiment rotates set<->condition across participants so no participant sees the
same event twice) plus one practice set. Each set has 50 % noise / 50 % signal:

  noise : slip < NOISE_MAX_MM.  Half have no loosening, half a *sham* loosening
          (same timing, finger target at the contact so nothing slips), so a
          loosening event is not by itself a cue.
  signal: SIGNAL_MIN_MM <= slip <= SIGNAL_MAX_MM, stratified over log-spaced bins
          so many trials sit near threshold. Drops (cube falls out) are rejected.

Ground truth = displacement of the cube relative to the gripper at the end of
the clip, from logged simulator poses.

Usage:
    python scripts/generate_stimuli.py --out stimuli --sets 3 --per-set 100
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slipsim.overlay import draw_overlay  # noqa: E402
from slipsim.rollout import FPS, TrialParams, cube_half_size, make_env, run_trial  # noqa: E402

CONDITIONS = ("default", "wrist", "overlay")
NOISE_MAX_MM = 0.6
SIGNAL_MIN_MM = 1.0
SIGNAL_MAX_MM = 16.0
SIGNAL_BINS = [1.0, 2.0, 4.0, 8.0, 16.0]  # log-spaced magnitude strata (mm)


def write_mp4(path: Path, frames: np.ndarray, fps: int = FPS):
    h, w = frames.shape[1:3]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()


def sample_params(kind: str, seed: int, rng: np.random.Generator) -> TrialParams:
    onset = float(rng.uniform(0.4, 1.4))
    if kind == "none":
        return TrialParams(seed=seed, loosen_ms=0, open_mm=0.0, loosen_onset_s=onset)
    ms = int(rng.choice([40, 50, 60, 70]))
    if kind == "sham":
        return TrialParams(seed=seed, loosen_ms=ms, open_mm=0.0, loosen_onset_s=onset)
    return TrialParams(seed=seed, loosen_ms=ms, open_mm=float(rng.uniform(1.0, 3.0)), loosen_onset_s=onset)


def bin_of(slip: float) -> int | None:
    for i in range(len(SIGNAL_BINS) - 1):
        if SIGNAL_BINS[i] <= slip < SIGNAL_BINS[i + 1] or (i == len(SIGNAL_BINS) - 2 and slip == SIGNAL_BINS[-1]):
            return i
    return None


def build_set(env, n: int, seed_base: int, rng: np.random.Generator, log) -> list[dict]:
    """Rejection-sample a set of n trials (no rendering) and return accepted param dicts."""
    n_sig = n // 2
    n_noise = n - n_sig
    n_bins = len(SIGNAL_BINS) - 1
    bin_quota = [n_sig // n_bins + (1 if i < n_sig % n_bins else 0) for i in range(n_bins)]
    noise_quota = {"none": n_noise // 2, "sham": n_noise - n_noise // 2}

    accepted: list[dict] = []
    seed = seed_base
    tries = 0
    while sum(bin_quota) > 0 or sum(noise_quota.values()) > 0:
        seed += 1
        tries += 1
        if tries > 50 * n:
            raise RuntimeError("rejection sampling is not converging; check calibration")
        if sum(noise_quota.values()) > 0 and (sum(bin_quota) == 0 or rng.random() < 0.3):
            kind = "none" if noise_quota["none"] > 0 and (noise_quota["sham"] == 0 or rng.random() < 0.5) else "sham"
        else:
            kind = "slip"
        p = sample_params(kind, seed, rng)
        r = run_trial(env, p, render=False)
        if not r.success_grasp:
            continue
        s = r.slip_end_mm
        if kind in ("none", "sham"):
            if s < NOISE_MAX_MM and noise_quota[kind] > 0:
                noise_quota[kind] -= 1
                accepted.append(dict(kind=kind, label=0, magnitude_bin=-1, **r.summary()))
        else:
            if r.dropped or not (SIGNAL_MIN_MM <= s <= SIGNAL_MAX_MM):
                continue
            b = bin_of(s)
            if b is not None and bin_quota[b] > 0:
                bin_quota[b] -= 1
                accepted.append(dict(kind=kind, label=1, magnitude_bin=b, **r.summary()))
        log(f"  tries={tries} accepted={len(accepted)}/{n} bins_left={bin_quota} noise_left={noise_quota}", end="\r")
    log("")
    return accepted


PARAM_KEYS = ("seed", "loosen_ms", "open_mm", "loosen_onset_s", "lift_height", "lift_s", "hold_s", "max_yaw")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("stimuli"))
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--per-set", type=int, default=100)
    ap.add_argument("--practice", type=int, default=10, help="trials in the practice set (0 = none)")
    ap.add_argument("--img", type=int, default=480, help="square render size (same for all conditions)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plan-only", action="store_true", help="sample and save the plan without rendering")
    args = ap.parse_args()

    log = lambda *a, **k: print(*a, **k, flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # The cube size is drawn when the env is built, so it is stored in the plan ("_meta")
    # and reused; every later env is then built with exactly the same cube.
    plan_path = args.out / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        meta = plan.get("_meta", {})
        env = make_env(cube_size=meta.get("cube_half_size_m"), seed=args.seed)
        log(f"loaded existing plan from {plan_path} (cube half-size {meta.get('cube_half_size_m')})")
    else:
        env = make_env(seed=args.seed)
        sets = [chr(ord("A") + i) for i in range(args.sets)]
        if args.practice:
            sets.append("practice")
        plan = {"_meta": {"cube_half_size_m": cube_half_size(env)}}
        for i, name in enumerate(sets):
            n = args.practice if name == "practice" else args.per_set
            log(f"sampling set {name} ({n} trials)")
            trials = build_set(env, n, seed_base=10_000 * (i + 1) + args.seed * 1_000_000, rng=rng, log=log)
            order = rng.permutation(len(trials))
            plan[name] = [dict(trial_id=f"{name}_{k:03d}", **trials[j]) for k, j in enumerate(order)]
        plan_path.write_text(json.dumps(plan, indent=1, default=float))
        log(f"wrote {plan_path}")

    if args.plan_only:
        return

    rows = []
    t0 = time.time()
    sets_only = {k: v for k, v in plan.items() if not k.startswith("_")}
    total = sum(len(v) for v in sets_only.values())
    done = 0
    for set_name, trials in sets_only.items():
        d = args.out / set_name
        d.mkdir(exist_ok=True)
        for t in trials:
            paths = {c: d / f"{t['trial_id']}_{c}.mp4" for c in CONDITIONS}
            if not all(p.exists() for p in paths.values()):
                r = run_trial(env, TrialParams(**{k: t[k] for k in PARAM_KEYS}), img_size=args.img)
                if abs(r.slip_end_mm - t["slip_end_mm"]) > 0.05:
                    raise RuntimeError(f"{t['trial_id']}: render rollout diverged from plan "
                                       f"({r.slip_end_mm:.3f} vs {t['slip_end_mm']:.3f} mm)")
                write_mp4(paths["default"], r.frames["default"])
                write_mp4(paths["wrist"], r.frames["wrist"])
                write_mp4(paths["overlay"], draw_overlay(r.frames["default"], r.contacts, r.anchors, r.world_to_px))
            for c in CONDITIONS:
                rows.append(dict(set=set_name, condition=c, clip=str(paths[c].relative_to(args.out)), **t))
            done += 1
            el = time.time() - t0
            log(f"rendered {done}/{total}  ({el:.0f}s, eta {el / done * (total - done):.0f}s)", end="\r")
    log("")

    with open(args.out / "stimuli.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    log(f"wrote {args.out / 'stimuli.csv'} ({len(rows)} clips)")


if __name__ == "__main__":
    main()
