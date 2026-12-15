#!/usr/bin/env python3
"""Draw the README figures from the committed results.

Reads only files in results/:
  results/final_consolidated_report.json   v4 studies (QNLI, SST-2, MRPC, RTE, E1)
  results/step5_main_check_report.json     Step 5 main study (216 runs)

Writes a light and a dark version of each figure to figures/readme/:
  qnli_accuracy_vs_time_{light,dark}.svg
  paired_differences_{light,dark}.svg
  cost_by_task_{light,dark}.svg

It also prints the numbers it plotted as a Markdown table.

Usage:
    pip install -e ".[viz]"
    python scripts/make_readme_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "readme"

# Three categorical slots, validated for both themes (colour-blind safe on all pairs).
THEMES = {
    "light": {
        "surface": "#ffffff", "ink": "#191919", "ink2": "#666666",
        "grid": "#e7e7e7", "axis": "#c2c2c2",
        "gate": "#257de0", "random": "#f47230", "plain": "#00b894",
    },
    "dark": {
        "surface": "#0d1117", "ink": "#efefef", "ink2": "#9c9c9c",
        "grid": "#30363d", "axis": "#484f58",
        "gate": "#338ced", "random": "#e76624", "plain": "#00a888",
    },
}

NAMES = {
    "gate": "LERNA gate",
    "random": "Random skipping",
    "plain": "Plain training, fewer steps",
}


def signed(v, digits=2):
    """Signed number with a true minus sign and no negative zero."""
    s = f"{v:+.{digits}f}"
    if float(s) == 0:
        s = f"{0:.{digits}f}"
    return s.replace("-", "\u2212")


def load():
    report = json.loads((RESULTS / "final_consolidated_report.json").read_text(encoding="utf-8"))
    step5 = json.loads((RESULTS / "step5_main_check_report.json").read_text(encoding="utf-8"))
    return report, step5


def arms(report, task, experiment_prefix):
    return {r["arm"]: r for r in report["rows"]
            if r["task"] == task and r["experiment"].startswith(experiment_prefix)}


def style(ax, c):
    ax.set_facecolor(c["surface"])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["axis"])
        ax.spines[side].set_linewidth(1)
    ax.tick_params(colors=c["ink2"], labelcolor=c["ink2"], length=0, labelsize=9)
    ax.grid(True, color=c["grid"], linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)


def titles(fig, c, title, subtitle):
    fig.text(0.015, 0.965, title, ha="left", va="top", fontsize=12.5, fontweight="semibold", color=c["ink"])
    fig.text(0.015, 0.905, subtitle, ha="left", va="top", fontsize=9, color=c["ink2"])


def dot(ax, x, y, color, c, size=64, z=5, **kw):
    ax.scatter(x, y, s=size, color=color, edgecolors=c["surface"], linewidths=2, zorder=z, **kw)


def save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}_{theme}.svg"
    fig.savefig(path, format="svg", facecolor=fig.get_facecolor(), metadata={"Date": None})
    plt.close(fig)
    return path


def fig_accuracy_vs_time(report, theme):
    c = THEMES[theme]
    v4 = arms(report, "QNLI", "V4")
    e1 = [r for r in report["rows"] if r["task"] == "QNLI" and r["experiment"].startswith("E1")]
    plain = sorted(
        [(r["mean_wall_seconds"], r["mean_accuracy"], r["std_accuracy"], r["mean_backward_calls"]) for r in e1]
        + [(v4[a]["mean_wall_seconds"], v4[a]["mean_accuracy"], v4[a]["std_accuracy"], v4[a]["mean_backward_calls"])
           for a in ("reduced_steps", "full_finetune")])

    fig, ax = plt.subplots(figsize=(7.6, 4.3), facecolor=c["surface"])
    fig.subplots_adjust(left=0.09, right=0.97, top=0.80, bottom=0.13)
    style(ax, c)
    titles(fig, c, "QNLI: accuracy against training time",
           "Ettin-150M, one V100 per run, fp32. Mean ± SD over seeds: 24 per arm, "
           "6 for the 1,309-, 3,928- and 5,238-step runs.")

    xs = [p[0] / 60 for p in plain]
    ys = [100 * p[1] for p in plain]
    ax.errorbar(xs, ys, yerr=[100 * p[2] for p in plain], fmt="none", ecolor=c["plain"],
                elinewidth=1, alpha=0.6, zorder=2)
    ax.plot(xs, ys, color=c["plain"], linewidth=2, solid_capstyle="round", solid_joinstyle="round",
            zorder=3)
    dot(ax, xs, ys, c["plain"], c, label=NAMES["plain"])
    offsets = {1309: (8, -14, "left"), 2619: (8, -14, "left"), 3928: (-8, 9, "right"),
               5238: (0, 11, "center"), 6548: (0, 18, "center")}
    for (sec, acc, _sd, steps), x, y in zip(plain, xs, ys):
        dx, dy, ha = offsets.get(int(round(steps)), (8, -14, "left"))
        text = f"{int(round(steps)):,} steps" + ("\n= full fine-tuning" if int(round(steps)) == 6548 else "")
        ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=8.5, color=c["ink2"])

    for arm, key, dy in (("gate", "gate", 6), ("control", "random", -9)):
        r = v4[arm]
        x, y = r["mean_wall_seconds"] / 60, 100 * r["mean_accuracy"]
        ax.errorbar([x], [y], yerr=[100 * r["std_accuracy"]], fmt="none", ecolor=c[key], elinewidth=1,
                    alpha=0.6, zorder=2)
        dot(ax, [x], [y], c[key], c, z=6, label=f"{NAMES[key]}, 60% of backward passes skipped")
        ax.annotate(NAMES[key], (x, y), xytext=(10, dy), textcoords="offset points", ha="left",
                    va="center", fontsize=9, color=c["ink"])

    ax.set_xlim(0, 30.5)
    ax.set_ylim(91.0, 93.6)
    ax.set_xlabel("Training time per run (minutes)", color=c["ink2"], fontsize=9.5)
    ax.set_ylabel("Validation accuracy (%)", color=c["ink2"], fontsize=9.5)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=c["ink"], handletextpad=0.3)
    for h in leg.legend_handles:
        h.set_sizes([50])
    return save(fig, "qnli_accuracy_vs_time", theme)


def paired_items(report, step5):
    ps = report["paired_statistics"]
    co = {a["label"]: a for a in step5["analysis"]["co_primary"]}
    eq = co["S1 P4 - equal-compute"]
    items = []
    for task, key in (("QNLI", "QNLI V4"), ("SST-2", "SST-2"), ("MRPC", "MRPC E3"), ("RTE", "RTE E3")):
        s = ps[key]
        items.append((f"{task}  \u00b7  vs random skipping", s["delta_acc_points"], s["ci95_points"], s["n_pairs"]))
    items.append(("QNLI  \u00b7  vs plain training, equal compute", eq["mean"], eq["ci95"], eq["n"]))
    return items


def fig_paired_differences(report, step5, theme):
    c = THEMES[theme]
    items = paired_items(report, step5)
    ys = [5.4, 4.4, 3.4, 2.4, 0.9]  # a gap before the last row, a different comparison

    fig, ax = plt.subplots(figsize=(7.6, 3.9), facecolor=c["surface"])
    fig.subplots_adjust(left=0.37, right=0.76, top=0.78, bottom=0.15)
    style(ax, c)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    titles(fig, c, "Paired differences in accuracy, 60% of backward passes skipped",
           "Same seeds in both arms; 95% confidence intervals. Rows 1–4: v4 studies. "
           "Last row: Step 5 main study (216 runs).")

    ax.axvline(0, color=c["ink2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate("no difference", (0, 6.05), ha="center", va="bottom", fontsize=8.5, color=c["ink2"],
                annotation_clip=False)
    for (label, mean, (lo, hi), n), y in zip(items, ys):
        ax.plot([lo, hi], [y, y], color=c["gate"], linewidth=2, solid_capstyle="round", zorder=3)
        dot(ax, [mean], [y], c["gate"], c, z=4)
        ax.text(1.03, y, f"{signed(mean)}  [{signed(lo)}, {signed(hi)}]", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=9, color=c["ink"])
        ax.text(1.03, y - 0.32, f"{n} pairs", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=8, color=c["ink2"])
        ax.text(-0.03, y, label, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9, color=c["ink"])
    ax.set_yticks([])
    ax.set_ylim(0.3, 6.0)
    ax.set_xlim(-2.3, 1.8)
    ax.set_xlabel("Gate minus comparator (accuracy points)", color=c["ink2"], fontsize=9.5)
    ax.spines["left"].set_visible(False)
    return save(fig, "paired_differences", theme)


TASKS = (("QNLI", "V4"), ("SST-2", "SST-2 Replication"), ("MRPC", "E3"), ("RTE", "E3"))


def task_table(report):
    table = []
    for task, prefix in TASKS:
        a = arms(report, task, prefix)
        table.append({
            "task": task,
            "seeds": a["full_finetune"]["n_valid_seeds"],
            "full": 100 * a["full_finetune"]["mean_accuracy"],
            "gate": 100 * a["gate"]["mean_accuracy"],
            "random": 100 * a["control"]["mean_accuracy"],
            "plain": 100 * a["reduced_steps"]["mean_accuracy"],
        })
    return table


def fig_cost_by_task(report, theme):
    c = THEMES[theme]
    table = task_table(report)

    fig, ax = plt.subplots(figsize=(7.6, 3.9), facecolor=c["surface"])
    fig.subplots_adjust(left=0.13, right=0.97, top=0.78, bottom=0.15)
    style(ax, c)
    ax.grid(True, axis="x")
    ax.grid(False, axis="y")
    titles(fig, c, "Accuracy cost of skipping 60% of backward passes, by task",
           "Accuracy minus full fine-tuning, mean over seeds. Plain training here uses as many "
           "backward passes as the gate.")

    ax.axvline(0, color=c["ink2"], linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.annotate("full fine-tuning", (0, 3.62), ha="right", va="bottom", fontsize=8.5, color=c["ink2"],
                xytext=(-4, 0), textcoords="offset points", annotation_clip=False)
    ys = [3, 2, 1, 0]
    for row, y in zip(table, ys):
        for key, dy in (("gate", 0.22), ("random", 0.0), ("plain", -0.22)):
            label = None if y != 3 else (NAMES[key] if key != "plain" else "Plain training, same backward passes")
            dot(ax, [row[key] - row["full"]], [y + dy], c[key], c, label=label)
        ax.annotate(signed(row["gate"] - row["full"]), (row["gate"] - row["full"], y + 0.22), xytext=(-9, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=8.5, color=c["ink2"])
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['task']}\n{r['seeds']} seeds" for r in table], color=c["ink"], fontsize=9)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlim(-10, 0.9)
    ax.set_xlabel("Accuracy points relative to full fine-tuning", color=c["ink2"], fontsize=9.5)
    ax.spines["left"].set_visible(False)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=8.5, labelcolor=c["ink"], handletextpad=0.3)
    for h in leg.legend_handles:
        h.set_sizes([50])
    return save(fig, "cost_by_task", theme)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "svg.fonttype": "path",
        "svg.hashsalt": "lerna-readme-figures",
    })
    report, step5 = load()
    for theme in THEMES:
        for path in (fig_accuracy_vs_time(report, theme),
                     fig_paired_differences(report, step5, theme),
                     fig_cost_by_task(report, theme)):
            print("wrote", path.relative_to(ROOT))

    print("\n| Task | Seeds | Full fine-tuning | LERNA gate | Random skipping | Plain training, same backward passes |")
    print("|---|---:|---:|---:|---:|---:|")
    for r in task_table(report):
        print(f"| {r['task']} | {r['seeds']} | {r['full']:.2f} | {r['gate']:.2f} | {r['random']:.2f} | {r['plain']:.2f} |")
    print()
    for label, mean, (lo, hi), n in paired_items(report, step5):
        print(f"{label}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}], {n} pairs")


if __name__ == "__main__":
    main()
