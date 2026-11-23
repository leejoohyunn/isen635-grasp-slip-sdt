#!/usr/bin/env python
"""Run the slip-detection experiment (yes/no SDT task) in a local OpenCV window.

Within-subjects, three blocks (one per viewing condition). Condition order and
which stimulus set is shown in which condition are both rotated by a 3x3 Latin
square on the participant number, so with 3 participants every condition appears
in every serial position and every set is paired with every condition once.

Each trial: fixation (0.5 s) -> clip plays once -> response screen.
Keys:  S = slip   N = no slip   (Esc = quit; progress so far is already saved)

Each block uses a balanced subset of its set (default 60 of 100 trials: 30 slip spread
evenly over the magnitude bins, 15 no-loosening + 15 sham). The subset is fixed per
set (slipsim/design.py), so all participants see the same trials for a given set.

Usage:
    python scripts/run_experiment.py --participant 1 --stim stimuli
    python scripts/run_experiment.py --participant 3 --stim stimuli --self   # experimenter's own (non-blind) data
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slipsim.design import select_trials  # noqa: E402

CONDITIONS = ("default", "wrist", "overlay")
CONDITION_TEXT = {
    "default": "Standard third-person camera.",
    "wrist": "Wrist-mounted camera (looks down between the fingers).",
    "overlay": "Third-person camera with contact markers.\n"
               "Green rings = where the fingers touch.\n"
               "Orange crosses = the grasp point on the cube.",
}
LATIN = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
WIN = "Slip detection"
DISPLAY = 720  # on-screen size; all clips share one source resolution and are scaled identically


def load_stimuli(stim_dir: Path):
    with open(stim_dir / "stimuli.csv") as f:
        rows = list(csv.DictReader(f))
    by = {}
    for r in rows:
        by.setdefault((r["set"], r["condition"]), []).append(r)
    return by


def canvas(lines, sub=None):
    img = np.full((DISPLAY, DISPLAY, 3), 40, np.uint8)
    y = DISPLAY // 2 - 30 * len(lines) // 2
    for ln in lines:
        (tw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(img, ln, ((DISPLAY - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2, cv2.LINE_AA)
        y += 38
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(img, sub, ((DISPLAY - tw) // 2, DISPLAY - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1, cv2.LINE_AA)
    return img


def wait_keys(keys, img=None):
    if img is not None:
        cv2.imshow(WIN, img)
    t0 = time.perf_counter()
    while True:
        k = cv2.waitKey(10) & 0xFF
        if k == 27:
            raise KeyboardInterrupt
        if k != 255 and chr(k).lower() in keys:
            return chr(k).lower(), time.perf_counter() - t0


def play(path: Path, fps: float):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (DISPLAY, DISPLAY), interpolation=cv2.INTER_LINEAR))
    cap.release()
    if not frames:
        raise RuntimeError(f"could not read {path}")
    period = 1.0 / fps
    t_next = time.perf_counter()
    for f in frames:
        cv2.imshow(WIN, f)
        t_next += period
        while time.perf_counter() < t_next:
            if (cv2.waitKey(1) & 0xFF) == 27:
                raise KeyboardInterrupt
    return frames[-1]


def fixation():
    img = np.full((DISPLAY, DISPLAY, 3), 40, np.uint8)
    c = DISPLAY // 2
    cv2.line(img, (c - 15, c), (c + 15, c), (235, 235, 235), 2)
    cv2.line(img, (c, c - 15), (c, c + 15), (235, 235, 235), 2)
    cv2.imshow(WIN, img)
    cv2.waitKey(500)


def run_block(trials, stim_dir, fps, writer, fh, meta, feedback=False):
    for i, t in enumerate(trials):
        fixation()
        last = play(stim_dir / t["clip"], fps)
        prompt = (last * 0.35).astype(np.uint8)
        for j, ln in enumerate(["Did the cube slip in the gripper?", "S = slip      N = no slip"]):
            (tw, _), _ = cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            cv2.putText(prompt, ln, ((DISPLAY - tw) // 2, DISPLAY // 2 + 45 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (255, 255, 255), 2, cv2.LINE_AA)
        key, rt = wait_keys("sn", prompt)
        resp = int(key == "s")
        if feedback:
            ok = resp == int(t["label"])
            truth = f"slip ({float(t['slip_end_mm']):.1f} mm)" if int(t["label"]) else "no slip"
            msg = ("Correct" if ok else "Incorrect") + f" - it was {truth}"
            cv2.imshow(WIN, canvas([msg]))
            cv2.waitKey(1200)
        if writer is not None:
            writer.writerow({**meta, "trial_index": i, "trial_id": t["trial_id"], "set": t["set"],
                             "clip": t["clip"], "label": t["label"], "kind": t["kind"],
                             "slip_end_mm": t["slip_end_mm"], "magnitude_bin": t["magnitude_bin"],
                             "response": resp, "rt_s": round(rt, 4)})
            fh.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", type=int, required=True, help="1, 2, 3, ... (sets Latin-square row)")
    ap.add_argument("--stim", type=Path, default=Path("stimuli"))
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--self", dest="is_self", action="store_true", help="flag experimenter's own (non-blind) data")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--no-practice", action="store_true")
    ap.add_argument("--per-block", type=int, default=60,
                    help="balanced trials per block (half slip / half no-slip); 0 = whole set")
    ap.add_argument("--max-trials", type=int, default=0, help="further truncate each block (dry run only)")
    args = ap.parse_args()

    by = load_stimuli(args.stim)
    sets = sorted({s for s, _ in by if s != "practice"})
    if len(sets) < 3:
        sys.exit(f"need 3 stimulus sets, found {sets}")
    row = LATIN[(args.participant - 1) % 3]
    cond_order = [CONDITIONS[k] for k in row]
    # Set for each condition. Order rotates as position = (cond - p) mod 3, sets rotate as (cond + p) mod 3,
    # so across 3 participants every set meets every condition once AND every block position once.
    set_for = {CONDITIONS[i]: sets[(i + args.participant - 1) % 3] for i in range(3)}

    rng = np.random.default_rng(1000 + args.participant)
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_path = args.out / f"P{args.participant:02d}_{stamp}.csv"
    fields = ["participant", "is_self", "block", "condition", "trial_index", "trial_id", "set", "clip",
              "label", "kind", "slip_end_mm", "magnitude_bin", "response", "rt_s", "timestamp"]

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    print(f"participant {args.participant}: order {cond_order}, sets {set_for}\nwriting {out_path}")
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        try:
            wait_keys(" ", canvas([
                "In each clip a robot grasps and lifts a red cube.",
                "Sometimes the cube SLIPS a little in the gripper.",
                "After each clip, press S if it slipped, N if not.",
                "About half of the clips contain a slip.",
            ], "press SPACE to start"))

            if not args.no_practice and ("practice", "default") in by:
                wait_keys(" ", canvas(["Practice (with feedback)"], "press SPACE"))
                for c in CONDITIONS:
                    pt = [dict(r, set="practice") for r in by[("practice", c)]][:4]
                    run_block(pt, args.stim, args.fps, None, None, {}, feedback=True)

            for b, cond in enumerate(cond_order):
                pool = by[(set_for[cond], cond)]
                keep = set(select_trials(pool, args.per_block))
                trials = [t for t in pool if t["trial_id"] in keep]
                rng.shuffle(trials)
                if args.max_trials:
                    trials = trials[: args.max_trials]
                wait_keys(" ", canvas([f"Block {b + 1} of 3", *CONDITION_TEXT[cond].split("\n"),
                                       f"{len(trials)} clips"], "press SPACE when ready"))
                meta = dict(participant=args.participant, is_self=int(args.is_self), block=b + 1, condition=cond,
                            timestamp=stamp)
                run_block(trials, args.stim, args.fps, writer, fh, meta)
                if b < 2:
                    wait_keys(" ", canvas(["Break. Rest as long as you like."], "press SPACE to continue"))
            wait_keys(" ", canvas(["Done - thank you!"], "press SPACE to close"))
        except KeyboardInterrupt:
            print("aborted; partial data saved")
    cv2.destroyAllWindows()
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
