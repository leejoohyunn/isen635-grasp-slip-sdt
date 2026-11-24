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


def info_transmitted(label, response) -> dict:
    """Information theory for the 2x2 stimulus-response matrix (bits per judgment).

    H_S: stimulus information, H_R: response information, H_T: information transmitted
    (H_S + H_R - H_SR), H_loss: information lost (H_S - H_T).
    """
    ct = pd.crosstab(pd.Series(label, name="s"), pd.Series(response, name="r")).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0).values / len(label)

    def H(p):
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    h_s, h_r, h_sr = H(ct.sum(1)), H(ct.sum(0)), H(ct.ravel())
    h_t = h_s + h_r - h_sr
    return dict(H_S=h_s, H_R=h_r, H_T=h_t, H_loss=h_s - h_t)


def fit_psychometric(slip_mm, response, fa_rate) -> dict:
    """Fit P(yes | slip) = F + (1 - F) * Phi(b * (log2(mm) - a)) by maximum likelihood.

    Cumulative-normal (probit) psychometric function on log slip size, the usual form for
    the method of constant stimuli. F (false alarm rate) is the guessing floor. Returns the
    slip size at 50% and 75% of the guessing-corrected function, i.e. where Phi reaches
    0.5 / 0.75 (75% threshold = 2 ** (a + z(0.75) / b)).
    """
    from scipy.optimize import minimize
    from scipy.stats import norm

    x, y = np.log2(np.asarray(slip_mm, float)), np.asarray(response, float)

    def nll(p):
        a, b = p
        P = np.clip(fa_rate + (1 - fa_rate) * norm.cdf((x - a) * b), 1e-9, 1 - 1e-9)
        return -(y * np.log(P) + (1 - y) * np.log(1 - P)).sum()

    r = minimize(nll, [1.0, 2.0], method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000))
    a, b = r.x
    return dict(fit_a_log2mm=a, fit_b=b, thresh50_mm=2 ** a, thresh75_mm=2 ** (a + norm.ppf(0.75) / b))


def pooled_by_condition(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled SDT, information transmitted, psychometric thresholds and FA by no-slip type."""
    rows = []
    for cond in CONDITIONS:
        g = df[df.condition == cond]
        m = from_responses(g.label, g.response)
        sig, noi = g[g.label == 1], g[g.label == 0]
        fa = noi.response.mean()
        rows.append(dict(
            condition=cond, n=len(g),
            hit_rate_raw=sig.response.mean(), fa_rate_raw=fa,
            accuracy=(g.response == g.label).mean(),
            d_prime=m.d_prime, c=m.c, beta=m.beta,
            fa_no_loosening=noi[noi.kind == "none"].response.mean(),
            fa_sham=noi[noi.kind == "sham"].response.mean(),
            **info_transmitted(g.label.values, g.response.values),
            **fit_psychometric(sig.slip_end_mm, sig.response, fa),
        ))
    return pd.DataFrame(rows)


def by_block(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b, g in df.groupby("block"):
        m = from_responses(g.label, g.response)
        rows.append(dict(block=b, n=len(g), accuracy=(g.response == g.label).mean(), d_prime=m.d_prime))
    return pd.DataFrame(rows)


def plots(pp: pd.DataFrame, mag: pd.DataFrame, pooled: pd.DataFrame, out: Path):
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

    from scipy.stats import norm

    colors = {"default": "#B8334A", "wrist": "#2A6FC4", "overlay": "#E8892A"}
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    xs = np.geomspace(0.8, 16, 200)
    for cond in CONDITIONS:
        g = mag[(mag.condition == cond) & (mag.bin != "noise")].sort_values("mid_mm")
        f = mag[(mag.condition == cond) & (mag.bin == "noise")].p_yes.iloc[0]
        fit = pooled.set_index("condition").loc[cond]
        curve = f + (1 - f) * norm.cdf((np.log2(xs) - fit.fit_a_log2mm) * fit.fit_b)
        ax.plot(xs, curve, color=colors[cond], lw=1.6, label=f"{cond} (75%: {fit.thresh75_mm:.1f} mm)")
        ax.plot(g.mid_mm, g.p_yes, "o", color=colors[cond])
        ax.plot([0.6], [f], "s", color=colors[cond], mfc="white")
        t75 = fit.thresh75_mm
        ax.plot([t75, t75], [0, f + 0.75 * (1 - f)], ls=":", color=colors[cond], lw=1)
        ax.plot([t75], [f + 0.75 * (1 - f)], "D", color=colors[cond], ms=5)
    ax.axhline(0.75, color="grey", ls="--", lw=0.8)
    ax.text(15.5, 0.73, "P = 0.75", color="grey", fontsize=7, va="top", ha="right")
    ax.set_xscale("log")
    ax.set_xticks([0.6, 1, 2, 4, 8, 16], ["no slip", "1", "2", "4", "8", "16"])
    ax.set_xlabel("slip size (mm, log scale)")
    ax.set_ylabel('P("slip")')
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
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
    pooled = pooled_by_condition(df)
    blocks = by_block(df)
    pp.to_csv(args.out / "sdt_by_participant.csv", index=False)
    sm.to_csv(args.out / "sdt_summary.csv", index=False)
    mag.to_csv(args.out / "hit_rate_by_magnitude.csv", index=False)
    pooled.to_csv(args.out / "pooled_by_condition.csv", index=False)
    blocks.to_csv(args.out / "by_block.csv", index=False)

    with pd.option_context("display.width", 140, "display.precision", 3):
        print(pp[["participant", "is_self", "condition", "n", "hit_rate", "fa_rate", "d_prime", "c", "beta"]]
              .to_string(index=False))
        print()
        print(sm[["subset", "condition", "n_participants", "d_prime_mean", "d_prime_se", "beta_mean", "beta_se"]]
              .to_string(index=False))
        print()
        print(pooled[["condition", "hit_rate_raw", "fa_rate_raw", "d_prime", "c", "beta", "H_S", "H_T", "H_loss",
                      "thresh50_mm", "thresh75_mm", "fa_no_loosening", "fa_sham"]].to_string(index=False))
        print()
        print(blocks.to_string(index=False))
    if not args.no_plots:
        plots(pp, mag, pooled, args.out)
    print(f"\nwrote results to {args.out}/")


if __name__ == "__main__":
    main()
