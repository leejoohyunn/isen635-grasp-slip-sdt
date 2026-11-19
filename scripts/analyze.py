#!/usr/bin/env python
"""Analyse slip-detection responses: d', c and beta per participant x condition.

Outputs (in --out):
  sdt_by_participant.csv  hits/misses/FA/CR, rates, d', c, beta, bootstrap 95% CIs
  sdt_summary.csv         mean +- SE across participants (non-self only, and all)
  hit_rate_by_magnitude.csv
  sdt.png                 d' and beta by condition, one line per participant
  psychometric.png        P("slip") vs slip magnitude per condition (FA rate at 0 mm)

Usage:
    python scripts/analyze.py --data data --out results
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slipsim.sdt import bootstrap_ci, from_responses  # noqa: E402

CONDITIONS = ["default", "wrist", "overlay"]
BIN_EDGES = [1.0, 2.0, 4.0, 8.0, 16.0]


def load(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.glob("P*.csv"))
    if not files:
        sys.exit(f"no P*.csv files in {data_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    dup = df.duplicated(["participant", "trial_id", "condition"], keep="last")
    if dup.any():
        print(f"warning: dropping {dup.sum()} duplicate trials (re-runs); keeping the latest")
        df = df[~dup]
    return df


def per_participant(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (p, cond), g in df.groupby(["participant", "condition"]):
        m = from_responses(g["label"], g["response"])
        rows.append(dict(participant=p, is_self=int(g["is_self"].max()), condition=cond,
                         n=len(g), **m.as_dict(), **bootstrap_ci(g["label"], g["response"]),
                         median_rt_s=g["rt_s"].median()))
    out = pd.DataFrame(rows)
    out["condition"] = pd.Categorical(out["condition"], CONDITIONS, ordered=True)
    return out.sort_values(["participant", "condition"])


def summary(pp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset, d in [("non_self", pp[pp.is_self == 0]), ("all", pp)]:
        for cond, g in d.groupby("condition", observed=True):
            r = dict(subset=subset, condition=cond, n_participants=len(g))
            for k in ["d_prime", "c", "beta", "hit_rate", "fa_rate"]:
                r[f"{k}_mean"] = g[k].mean()
                r[f"{k}_se"] = g[k].std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan
            rows.append(r)
    return pd.DataFrame(rows)


def by_magnitude(df: pd.DataFrame) -> pd.DataFrame:
    sig = df[df.label == 1].copy()
    sig["bin"] = pd.cut(sig.slip_end_mm, BIN_EDGES, include_lowest=True)
    hr = sig.groupby(["condition", "bin"], observed=True).agg(
        p_yes=("response", "mean"), n=("response", "size"), mid_mm=("slip_end_mm", "median")).reset_index()
    fa = df[df.label == 0].groupby("condition").agg(p_yes=("response", "mean"), n=("response", "size")).reset_index()
    fa["bin"], fa["mid_mm"] = "noise", 0.0
    return pd.concat([fa, hr], ignore_index=True)


def plots(pp: pd.DataFrame, mag: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    x = np.arange(len(CONDITIONS))
    for ax, key, ylab in [(axes[0], "d_prime", "d′ (sensitivity)"), (axes[1], "beta", "β (criterion)")]:
        for p, g in pp.groupby("participant"):
            g = g.set_index("condition").reindex(CONDITIONS)
            style = "--" if g["is_self"].max() == 1 else "-"
            lo, hi = g[f"{key}_lo"], g[f"{key}_hi"]
            ax.errorbar(x + 0.04 * (p - 2), g[key], yerr=[g[key] - lo, hi - g[key]], fmt="o" + style,
                        capsize=3, label=f"P{p}" + (" (self)" if style == "--" else ""))
        ax.set_xticks(x, CONDITIONS)
        ax.set_ylabel(ylab)
        if key == "beta":
            ax.axhline(1, color="grey", lw=0.8)
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "sdt.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 3.8))
    for cond in CONDITIONS:
        g = mag[mag.condition == cond].sort_values("mid_mm")
        ax.plot(g.mid_mm.clip(lower=0.5), g.p_yes, "o-", label=cond)
    ax.set_xscale("log")
    ax.set_xlabel("slip magnitude (mm, log; leftmost point = no-slip trials)")
    ax.set_ylabel('P("slip")')
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "psychometric.png", dpi=150)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load(args.data)
    pp = per_participant(df)
    sm = summary(pp)
    mag = by_magnitude(df)
    pp.to_csv(args.out / "sdt_by_participant.csv", index=False)
    sm.to_csv(args.out / "sdt_summary.csv", index=False)
    mag.to_csv(args.out / "hit_rate_by_magnitude.csv", index=False)

    with pd.option_context("display.width", 140, "display.precision", 3):
        print(pp[["participant", "is_self", "condition", "n", "hit_rate", "fa_rate", "d_prime", "c", "beta"]]
              .to_string(index=False))
        print()
        print(sm[["subset", "condition", "n_participants", "d_prime_mean", "d_prime_se", "beta_mean", "beta_se"]]
              .to_string(index=False))
    if not args.no_plots:
        plots(pp, mag, args.out)
    print(f"\nwrote results to {args.out}/")


if __name__ == "__main__":
    main()
