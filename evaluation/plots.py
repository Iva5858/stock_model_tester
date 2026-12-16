"""Static research figures (PNG, light mode) for the strategy suite.

Colors use the validated default categorical order (slots in fixed order,
never cycled); text stays in neutral inks; one axis per chart.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates  # noqa: E402
import matplotlib.transforms  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
DIVERGING = ["#c0392b", "#e8a39b", "#f2f2f2", "#9cc3ee", "#1f63b5"]


def _overlaps(b, boxes, pad=3.0):
    return any(not (b.x1 + pad < o.x0 or o.x1 + pad < b.x0 or b.y1 + pad < o.y0 or o.y1 + pad < b.y0)
               for o in boxes)


def _place_labels(ax, xs, ys, labels, offsets=None, fontsize=7.5):
    """Greedy collision avoidance: try a few offsets per label, keep the first
    whose box does not overlap an already placed label or marker."""
    fig = ax.figure
    fig.canvas.draw()  # finalise layout so text extents are measured correctly
    renderer = fig.canvas.get_renderer()
    if offsets is None:
        offsets = [(5, 3), (5, -9), (-5, 3), (-5, -9)]
        for r in (14, 22, 30, 40):
            offsets += [(6, r), (6, -r - 6), (-6, r), (-6, -r - 6), (r + 6, -3), (-r - 6, -3)]
    # markers are obstacles too
    placed = []
    for x, y in zip(xs, ys):
        cx, cy = ax.transData.transform((x, y))
        placed.append(matplotlib.transforms.Bbox([[cx - 4, cy - 4], [cx + 4, cy + 4]]))
    order = np.argsort(-np.asarray(ys))
    for i in order:
        txt = None
        for dx, dy in offsets:
            ha = "left" if dx >= 0 else "right"
            far = abs(dx) > 8 or abs(dy) > 12
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=fontsize, color=TEXT, ha=ha, va="center",
                            arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if far else None)
            bb = t.get_window_extent(renderer)
            if not _overlaps(bb, placed):
                txt = t
                placed.append(bb)
                break
            t.remove()
        if txt is None:  # fall back to the first offset
            dx, dy = offsets[0]
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=fontsize, color=TEXT)
            placed.append(t.get_window_extent(renderer))


def _end_labels(ax, ends: list[tuple[str, pd.Timestamp, float]], min_gap_pts=11):
    """Right-edge line labels, nudged apart vertically so none collide."""
    fig = ax.figure
    trans = ax.transData
    pts = sorted(((trans.transform((matplotlib.dates.date2num(x), y))[1], name, x, y)
                  for name, x, y in ends))
    adj = []
    for ypix, name, x, y in pts:
        if adj and ypix - adj[-1][0] < min_gap_pts * fig.dpi / 72:
            ypix = adj[-1][0] + min_gap_pts * fig.dpi / 72
        adj.append((ypix, name, x, y))
    for ypix, name, x, y in adj:
        ty = trans.transform((matplotlib.dates.date2num(x), y))[1]
        ax.annotate(f" {name}", (x, y), xytext=(4, (ypix - ty) * 72 / fig.dpi), textcoords="offset points",
                    fontsize=8, color=TEXT, va="center")


def _style(ax, title: str, subtitle: str | None = None):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold", pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=TEXT_2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def equity_curves(series: dict[str, pd.Series], holdout_start: str, path: Path,
                  title: str = "Growth of $1 (log scale, net of costs)"):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    start = max(s.dropna().index[0] for s in series.values())
    ends = []
    for i, (name, r) in enumerate(series.items()):
        r = r.loc[start:].fillna(0.0)
        w = (1 + r).cumprod()
        color = NEUTRAL if name.startswith("SPY") else SERIES[i % len(SERIES)]
        lw = 1.6 if name.startswith("SPY") else 2.0
        ax.plot(w.index, w.values, color=color, lw=lw, label=name)
        ends.append((name, w.index[-1], float(w.values[-1])))
    ax.set_yscale("log")
    ax.set_xlim(right=ends[0][1] + pd.Timedelta(days=1500))
    _end_labels(ax, ends)
    ax.axvline(pd.Timestamp(holdout_start), color=TEXT_2, lw=1, ls="--")
    ax.text(pd.Timestamp(holdout_start), ax.get_ylim()[1], " holdout →", color=TEXT_2, fontsize=8, va="top")
    _style(ax, title, f"Common start {start.date()}; vertical line = start of untouched holdout period")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _save(fig, path)


def drawdowns(series: dict[str, pd.Series], path: Path):
    n = len(series)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.6 * n + 0.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    start = max(s.dropna().index[0] for s in series.values())
    for i, (ax, (name, r)) in enumerate(zip(axes, series.items())):
        w = (1 + r.loc[start:].fillna(0)).cumprod()
        dd = w / w.cummax() - 1
        color = NEUTRAL if name.startswith("SPY") else SERIES[i % len(SERIES)]
        ax.fill_between(dd.index, dd.values, 0, color=color, alpha=0.35, lw=0)
        ax.plot(dd.index, dd.values, color=color, lw=1.2)
        ax.text(0.005, 0.08, f"{name}   worst {dd.min():.0%}", transform=ax.transAxes, fontsize=8, color=TEXT)
        _style(ax, "Drawdowns from previous peak" if i == 0 else "")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _save(fig, path)


def dev_vs_holdout(rows: pd.DataFrame, bench_label: str, path: Path):
    """Dumbbell chart: development vs holdout Sharpe per strategy.

    rows: index=label, columns dev_sharpe, holdout_sharpe."""
    d = rows.dropna().sort_values("holdout_sharpe")
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(d) + 1.6))
    y = np.arange(len(d))
    ax.hlines(y, d.dev_sharpe, d.holdout_sharpe, color=GRID, lw=2.5, zorder=1)
    ax.scatter(d.dev_sharpe, y, s=40, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=3,
               label="Development (≤ 2017)")
    ax.scatter(d.holdout_sharpe, y, s=40, color=SERIES[1], edgecolor="white", linewidth=1.5, zorder=3,
               label="Holdout (2018 →)")
    ax.axvline(0, color=TEXT_2, lw=0.8)
    if bench_label in d.index:
        ax.axvline(d.loc[bench_label, "holdout_sharpe"], color=NEUTRAL, lw=1, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=8, color=TEXT)
    for t in ax.get_yticklabels():
        if t.get_text() == bench_label:
            t.set_fontweight("bold")
    ax.set_xlabel("Annualised Sharpe ratio (excess of T-bills)", color=TEXT_2, fontsize=9)
    _style(ax, "Does development performance survive out of sample?",
           "Sorted by holdout Sharpe; dashed line = SPY buy & hold in the holdout")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, path)


def sharpe_intervals(rows: pd.DataFrame, bench_value: float, path: Path, period: str):
    """rows: index=label, columns sharpe, lo, hi; sorted for display."""
    d = rows.dropna(subset=["sharpe"]).sort_values("sharpe")
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(d) + 1.4))
    y = np.arange(len(d))
    ax.hlines(y, d["lo"], d["hi"], color=SERIES[0], lw=2, alpha=0.45)
    ax.scatter(d["sharpe"], y, color=SERIES[0], s=34, zorder=3, edgecolor="white", linewidth=1.5)
    ax.axvline(bench_value, color=NEUTRAL, lw=1.2, ls="--")
    ax.axvline(0, color=TEXT_2, lw=0.8)
    ax.text(bench_value, len(d) - 0.3, " SPY", color=TEXT_2, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=8, color=TEXT)
    ax.set_xlabel("Annualised Sharpe ratio (excess of T-bills), 95% stationary-bootstrap interval",
                  color=TEXT_2, fontsize=9)
    _style(ax, f"Sharpe ratio with uncertainty — {period}")
    _save(fig, path)


def breakeven_costs(rows: pd.Series, path: Path, assumed: pd.Series):
    """rows: label -> one-way cost (bps) at which full-period Sharpe hits 0."""
    d = rows.sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(d) + 1.4))
    y = np.arange(len(d))
    shown = d.clip(lower=0, upper=40).fillna(40)
    ax.barh(y, shown.values, color=SERIES[0], height=0.6)
    for i, (label, v) in enumerate(d.items()):
        txt = ">40 (never)" if not np.isfinite(v) or v > 40 else ("<0 (loses gross)" if v <= 0 else f"{v:.0f}")
        ax.text(max(shown.iloc[i], 0) + 0.8, i, txt, va="center", fontsize=7.5, color=TEXT)
        a = assumed.get(label)
        if a is not None and np.isfinite(a):
            ax.plot([a, a], [i - 0.35, i + 0.35], color=TEXT, lw=1.5)
    ax.set_yticks(y)
    ax.set_yticklabels(d.index, fontsize=8, color=TEXT)
    ax.set_xlim(0, 52)
    ax.set_xlabel("One-way trading cost (bps) at which the Sharpe ratio falls to zero; tick = cost assumed",
                  color=TEXT_2, fontsize=9)
    _style(ax, "How much trading cost can each strategy absorb?")
    _save(fig, path)


def monthly_ic(ic: pd.Series, path: Path):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    colors = [SERIES[0] if v >= 0 else SERIES[1] for v in ic.values]
    ax.bar(ic.index, ic.values, width=22, color=colors, lw=0)
    ax.plot(ic.index, ic.rolling(12, min_periods=6).mean().values, color=TEXT, lw=1.6, label="12-month average")
    ax.axhline(0, color=TEXT_2, lw=0.8)
    t = ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic))
    _style(ax, "ML ranker: out-of-sample rank IC each month",
           f"Cross-sectional Spearman corr. of predicted vs realised 21-day returns. "
           f"Mean {ic.mean():.3f}, t = {t:.1f}, positive in {(ic > 0).mean():.0%} of {len(ic)} months")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _save(fig, path)


def correlation_heatmap(rets: pd.DataFrame, path: Path, title: str):
    corr = rets.corr()
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", DIVERGING)
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.42 * n + 2.5, 0.42 * n + 1.6))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=7, color=TEXT)
    ax.set_yticklabels(corr.index, fontsize=7, color=TEXT)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{corr.values[i, j]:.1f}", ha="center", va="center", fontsize=6,
                    color=TEXT if abs(corr.values[i, j]) < 0.6 else "white")
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02).ax.tick_params(labelsize=7, colors=TEXT_2)
    _save(fig, path)


def rolling_sharpe(series: dict[str, pd.Series], bench: pd.Series, path: Path, window: int = 756,
                   holdout_start: str | None = None):
    """Small multiples: each strategy's rolling ``window``-session Sharpe (on
    total returns, annualised) against the benchmark's, one panel each."""
    def roll(r: pd.Series) -> pd.Series:
        r = r.dropna()
        m, s = r.rolling(window, min_periods=window).mean(), r.rolling(window, min_periods=window).std()
        return (m / s * np.sqrt(252)).dropna()

    b = roll(bench)
    names = list(series)
    ncol = 3
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.1 * nrow + 0.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for i, ax in enumerate(axes):
        if i >= len(names):
            ax.axis("off")
            continue
        s = roll(series[names[i]])
        ax.plot(b.index, b.values, color=NEUTRAL, lw=1.0)
        ax.plot(s.index, s.values, color=SERIES[0], lw=1.4)
        ax.axhline(0, color=GRID, lw=0.8)
        if holdout_start:
            ax.axvline(pd.Timestamp(holdout_start), color=TEXT_2, lw=0.6, ls=":")
        _style(ax, "")
        ax.set_title(names[i], loc="left", fontsize=9, color=TEXT)
    fig.suptitle(f"Rolling {window // 252}-year Sharpe (blue) vs SPY (grey); dotted line = holdout start",
                 x=0.01, ha="left", fontsize=11, color=TEXT, fontweight="bold")
    _save(fig, path)
