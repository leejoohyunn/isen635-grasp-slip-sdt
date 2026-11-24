#!/usr/bin/env python
"""Overlay marker statistics on the no-slip trials actually shown in the experiment.

Re-runs each no-slip rollout (no rendering) and counts, per frame of the lift phase,
how many contact rings the overlay draws (same projection and merging as overlay.py).
Reports rings per frame and how many times the ring count changes within a clip,
plus the image scale at the cube in the default view (px per mm).

Usage:
    python scripts/overlay_stats.py --stim stimuli --out results
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slipsim.design import select_trials  # noqa: E402
from slipsim.overlay import _merge, _px  # noqa: E402
from slipsim.rollout import TrialParams, make_env, run_trial  # noqa: E402

PARAM_KEYS = ("seed", "loosen_ms", "open_mm", "loosen_onset_s", "lift_height", "lift_s", "hold_s", "max_yaw")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stim", type=Path, default=Path("stimuli"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--per-block", type=int, default=60)
    ap.add_argument("--img", type=int, default=480)
    args = ap.parse_args()

    plan = json.loads((args.stim / "plan.json").read_text())
    env = make_env(cube_size=plan.get("_meta", {}).get("cube_half_size_m"))
    rows, per_frame, px_per_mm = [], [], []
    for set_name in sorted(k for k in plan if k != "practice" and not k.startswith("_")):
        keep = set(select_trials([dict(t, set=set_name) for t in plan[set_name]], args.per_block))
        for t in plan[set_name]:
            if t["trial_id"] not in keep or int(t["label"]) != 0:
                continue
            r = run_trial(env, TrialParams(**{k: t[k] for k in PARAM_KEYS}), render=False)
            W = r.world_to_px
            n = [len(_merge(_px(c, W, args.img, args.img))) for c in r.contacts[r.lift_start_frame:]]
            per_frame += n
            a = np.array(r.anchors[r.lift_start_frame][0])
            p = _px([a, a + [0, 0, 0.01]], W, args.img, args.img)
            px_per_mm.append(np.linalg.norm(p[0] - p[1]) / 10)
            rows.append(dict(trial_id=t["trial_id"], kind=t["kind"], frames=len(n),
                             rings_mean=np.mean(n), ring_count_changes=int(np.sum(np.diff(n) != 0))))
            print(f"{t['trial_id']}: rings/frame {np.mean(n):.1f}, changes {rows[-1]['ring_count_changes']}",
                  flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "overlay_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ch = np.array([r["ring_count_changes"] for r in rows])
    print(f"\n{len(rows)} no-slip trials: rings per frame mean {np.mean(per_frame):.2f} "
          f"(range {min(per_frame)}-{max(per_frame)}); ring-count changes per clip median {np.median(ch):.0f} "
          f"(range {ch.min()}-{ch.max()}); default-view scale {np.mean(px_per_mm):.2f} px/mm")


if __name__ == "__main__":
    main()
