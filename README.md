# Detecting grasp slips from a robot-manipulation camera view

ISEN 635 semester project (Candidate 2). Signal Detection Theory experiment: can a
viewer tell from a single camera view whether a grasped cube slipped in a robot's
gripper? Compares three viewing conditions on d′ (sensitivity) and β (criterion).

| condition | view |
|---|---|
| `default` | robosuite `agentview` third-person camera |
| `wrist`   | `robot0_eye_in_hand` wrist camera |
| `overlay` | `agentview` + contact-highlight markers (green ring = finger contact, orange cross = grasp point fixed to the cube) |

## Environment

Uses the existing `physical-ai` conda env (robosuite 1.5.2, MuJoCo 3.9):

```bash
conda activate physical-ai
pip install -r requirements.txt   # only if something is missing
```

## Pipeline

```bash
# 1. Stimuli: 3 sets x 100 trials (+10 practice), each rendered in all 3 views (~10 min)
python scripts/generate_stimuli.py --out stimuli --sets 3 --per-set 100 --practice 10

# 2. Run a participant (OpenCV window; S = slip, N = no slip, Esc = quit)
python scripts/run_experiment.py --participant 1 --stim stimuli
python scripts/run_experiment.py --participant 2 --stim stimuli
python scripts/run_experiment.py --participant 3 --stim stimuli --self   # experimenter: flagged non-blind
#    dry run: add --max-trials 5 --no-practice

# 3. Analysis -> results/
#    SDT per participant (+bootstrap CIs), pooled d'/c/beta, information transmitted
#    (H_S, H_T, H_loss), probit psychometric fits (50%/75% thresholds), FA by no-slip
#    type, d' by block, figures sdt.png / psychometric.png
python scripts/analyze.py --data data --out results
#    overlay ring counts on the 90 no-slip clips shown + default-view px/mm (re-simulates, ~1 min)
python scripts/overlay_stats.py --stim stimuli --out results

# tests
python -m pytest -q tests
```

## How slips are produced

`slipsim/rollout.py` runs a scripted grasp-and-lift in robosuite `Lift` (Panda, OSC
controller, 100 Hz control, 20 fps video). Partway through the lift, the finger
position target is set `open_mm` beyond the first-touch finger opening for
`loosen_ms` ms, then re-closed. While loose the cube falls relative to the gripper,
so slip size scales with duration (≈1 mm at 40 ms, ≈4 mm at 50 ms, ≈8 mm at 60 ms,
≈13 mm at 70 ms; ≥80 ms usually drops the cube and is excluded). The target change is
1–3 mm, so the fingers do not visibly open.

**Ground truth** = displacement of the cube relative to the gripper at the end of the
clip, from logged simulator poses (`slip_end_mm`).

Each set is 50 % noise / 50 % signal:

- **noise**: slip < 0.6 mm. Half with no loosening, half with a *sham* loosening
  (same timing, target at the contact, so nothing slips). This makes sure a
  loosening event does not by itself signal a slip.
- **signal**: 1–16 mm, stratified evenly across bins 1–2, 2–4, 4–8 and 8–16 mm,
  so many trials are near threshold.

The loosening onset is random (0.4–1.4 s into the lift). Every clip is rendered at
the same resolution (480², shown at 720²), and all three views of a trial come from
one identical physics rollout.

## Design / counterbalancing

Within-subjects, 3 blocks of **60 trials** (about 25 min per participant). Each block
uses a fixed balanced subset of its 100-trial set (`slipsim/design.py`): 30 slip trials
spread over the magnitude bins (8/8/7/7) and 30 no-slip trials (15 no-loosening +
15 sham). The subset is the same for every participant and view; `--per-block 0` uses
all 100 trials. `run_experiment.py` uses a 3×3 Latin square on the participant
number for **condition order**, and an orthogonal rotation for **which stimulus set
is shown in which condition**. Across 3 participants, every set meets every
condition once and every block position once, and no participant sees the same
event twice. Practice: 4 clips per view with feedback (not logged).

| P | block 1 | block 2 | block 3 |
|---|---|---|---|
| 1 | default/A | wrist/B | overlay/C |
| 2 | wrist/C | overlay/A | default/B |
| 3 | overlay/B | default/C | wrist/A |

## Analysis

`slipsim/sdt.py`: hit/FA rates with the log-linear correction (Hautus 1995),
d′ = z(H) − z(F), c = −(z(H)+z(F))/2, β = exp(d′·c). β > 1 (c > 0) is conservative,
meaning the viewer tends to pass bad grasps. `analyze.py` writes per-participant
values with bootstrap 95 % CIs, means ± SE (with and without the self-flagged
participant), hit rate by slip magnitude (a psychometric fallback for difference
thresholds), and plots.

## Layout

```
slipsim/rollout.py     scripted rollout, slip injection, ground truth, rendering
slipsim/overlay.py     contact-marker overlay (projected MuJoCo contacts)
slipsim/sdt.py         d', c, beta, bootstrap CIs
slipsim/design.py      balanced 60-trial subset per set
scripts/generate_stimuli.py
scripts/run_experiment.py
scripts/analyze.py
stimuli/plan.json      sampled trial parameters (videos are regenerated from this; not committed)
data/                  raw response CSVs, one per session
```

## Limitations

Simulator frames are cleaner than real camera feeds, so results compare views
rather than predicting absolute field performance. Slips here are mostly vertical
translations; rotational slips are not sampled separately.
