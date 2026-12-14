"""Render the three RL figures at the single-column width of the manuscript."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from benchmark.metrics import BUDGET
from benchmark.results import FIGURE, PAPER, SEEDS, TASKS, load_runs, output_path

DARK, PURPLE, TEAL = "#252538", "#8070c5", "#008f83"
WIDTH = 370.62 / 72
GUA = "litr_prior_ablation_"
TASK_ORDER = sorted(
    PAPER, key=lambda t: (t.startswith(("qsar_", "qed")), TASKS[t]["label"].casefold())
)
LABELS = [TASKS[t]["label"] for t in TASK_ORDER]


def data(rows):
    """Arrays have shape (tasks, seeds, endpoints), with AUC first."""
    index = {(r["model"], r["task"], r["seed"]): r for r in rows}
    return {
        model: np.array(
            [
                [
                    [index[model, t, s][field] for field in ("auc10", "top10", "calls")]
                    for s in SEEDS
                ]
                for t in TASK_ORDER
            ]
        )
        for model in sorted({r["model"] for r in rows})
    }


def save(fig, name, output):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(output_path(output / f"{name}.{extension}"), dpi=600)
    plt.close(fig)


def compare(scores, output, *, external):
    if external:
        models = list(FIGURE.values())
        names = ["MANGO\nCuMAr 2M", "ACEGEN", "REINVENT4", "DrugEx"]
        colors = [TEAL, "#858585", "#555555", "#b0b0b0"]
    else:
        models = [GUA + "smiles_atomwise_75aug", "new_cumar_2M", "new_cumar_10M", "new_cumar_50M"]
        names = ["GuacaMol", "CuMAr 2M", "CuMAr 10M", "CuMAr 50M"]
        colors = ["#555555", TEAL, "#a795cd", PURPLE]
    fig = plt.figure(figsize=(WIDTH, (248.97 if external else 261.35) / 72))
    ax = fig.add_axes([0.225, 0.135, 0.407, 0.78])
    means = np.column_stack([scores[m][:, :, 0].mean(axis=1) for m in models])
    table = np.vstack([means, means.sum(0)])
    # The sum row uses the mean for color so that the scale remains 0 to 1.
    cmap = LinearSegmentedColormap.from_list("scores", ["#fbfaff", "#e1dbf2", "#b6a3eb"])
    image = ax.imshow(np.vstack([means, means.mean(0)]), aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(4), names if external else ["GuacaMol\nSMILES 75%", *names[1:]])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(table)), [*LABELS, "Sum across tasks"], fontsize=5.8)
    ax.tick_params(length=0, pad=3)
    ax.set_xticks(np.arange(-0.5, 4), minor=True)
    ax.set_yticks(np.arange(-0.5, len(table)), minor=True)
    ax.grid(which="minor", color="white", lw=0.4)
    ax.tick_params(which="minor", length=0)
    for i, row in enumerate(table):
        for j, value in enumerate(row):
            short = i < len(means) and (scores[models[j]][i, :, 2] < BUDGET).any()
            label = f"{value:.2f}" + ("†" if external and short else "")
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=6.2,
                fontweight="bold" if value == row.max() and value > 0 else "normal",
            )
    ax.axhline(len(means) - 0.5, color=DARK, lw=0.5)
    if external:
        ax.axvline(0.5, color=TEAL, lw=0.65)
        ax.get_xticklabels()[0].set_fontweight("bold")
    ax.spines[:].set_visible(False)
    fig.text(0.025, 0.96, "a", fontweight="bold", fontsize=6.8, va="top")
    for k, bottom in enumerate((0.58, 0.16)):
        axis = fig.add_axes([0.768, bottom, 0.209, 0.3])
        for i, (model, color) in enumerate(zip(models, colors, strict=True)):
            values = scores[model][:, :, k].sum(axis=0)
            emphasize = external and i == 0
            axis.scatter(
                values,
                i + np.linspace(-0.08, 0.08, 5),
                s=9 if emphasize else 6,
                color=color,
                edgecolor="white",
                linewidth=0.25,
                zorder=4,
            )
            axis.errorbar(
                values.mean(),
                i,
                xerr=values.std(ddof=1),
                fmt="D",
                ms=3.8 if emphasize else 3,
                color=color,
                mec="white",
                mew=0.3,
                capsize=1.4,
                lw=0.75 if emphasize else 0.55,
                zorder=5,
            )
        axis.set_yticks(range(4), names, fontsize=5.8)
        if external:
            axis.get_yticklabels()[0].set_fontweight("bold")
            axis.set_title(
                ["Sum of PMO AUC Top-10", "Sum of terminal Top-10 scores"][k], fontsize=6.2, pad=6
            )
        axis.set_ylim(3.5, -0.5)
        axis.tick_params(axis="y", length=0, pad=3)
        axis.grid(axis="x", color="#e7e5ed", lw=0.4)
        axis.set_axisbelow(True)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.spines["bottom"].set_color("#b5b2be")
        axis.margins(x=0.14)
        axis.text(-0.26, 1.075, "bc"[k], transform=axis.transAxes, fontweight="bold", fontsize=6.8)
        axis.set_xlabel(["Sum AUC Top-10", "Sum terminal Top-10"][k], labelpad=2)
    bar = fig.colorbar(
        image, cax=fig.add_axes([0.225, 0.097, 0.407, 0.012]), orientation="horizontal"
    )
    bar.set_ticks([0, 0.5, 1])
    bar.outline.set_visible(False)
    bar.set_label("Task-level PMO AUC Top-10", labelpad=2)
    save(fig, "Figure3_RL_benchmark" if external else "FigureS5_corpora", output)


def style(ax, letter):
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#b5b2be")
    ax.spines["bottom"].set_color("#b5b2be")
    ax.grid(axis="y", color="#e7e5ed", lw=0.4)
    ax.set_axisbelow(True)
    ax.text(-0.27, 1.055, letter, transform=ax.transAxes, fontsize=6.8, fontweight="bold")


def sequence_design(scores, output):
    def vals(model):
        return scores[model][:, :, 0].sum(axis=0)

    def taskmean(model, task):
        return scores[model][TASK_ORDER.index(task), :, 0].mean()

    fig = plt.figure(figsize=(WIDTH, 262.62 / 72))
    ax1 = fig.add_axes([0.102, 0.57, 0.285, 0.33])
    ax2 = fig.add_axes([0.102, 0.13, 0.285, 0.32])
    ax3 = fig.add_axes([0.648, 0.135, 0.327, 0.78])
    levels = [0, 25, 50, 75, 95, 100]
    vs = [vals(GUA + f"smiles_atomwise_{a}aug") for a in levels]
    ax1.plot(range(6), [v.mean() for v in vs], color=PURPLE, lw=0.75)
    for x, v in enumerate(vs):
        ax1.scatter(x + np.linspace(-0.065, 0.065, 5), v, s=5, color=PURPLE, zorder=3)
        ax1.errorbar(
            x, v.mean(), yerr=v.std(ddof=1), fmt="D", color=PURPLE, ms=3.4, capsize=1.5, lw=0.65
        )
    ax1.set_xticks(range(6), [str(v) for v in levels])
    ax1.set_xlabel("SMILES augmentation (%)")
    ax1.set_ylabel("Sum of PMO AUC Top-10")
    style(ax1, "a")
    ax1.margins(y=0.15)
    reps = ["SMILES", "SELFIES", "AIS", "DeepSMILES", "SAFE"]
    for j, token in enumerate(["atomwise", "bpe"]):
        for i, rep in enumerate(reps):
            model = (
                GUA
                + rep.lower()
                + "_"
                + token
                + ("_75aug" if rep == "SMILES" and token == "atomwise" else "")
            )
            v = vals(model)
            x = i + [-0.16, 0.16][j]
            c = [PURPLE, TEAL][j]
            ax2.scatter(x + np.linspace(-0.035, 0.035, 5), v, s=5, color=c, zorder=3)
            ax2.errorbar(
                x,
                v.mean(),
                yerr=v.std(ddof=1),
                fmt=["o", "s"][j],
                color=c,
                ms=3.4,
                capsize=1.5,
                lw=0.65,
                label=["Atomwise", "BPE"][j] if i == 0 else None,
            )
    ax2.set_xticks(range(5), reps, rotation=20, ha="right")
    ax2.set_ylabel("Sum of PMO AUC Top-10")
    ax2.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.145))
    style(ax2, "b")
    ax2.margins(y=0.15)
    diff = []
    for task in TASK_ORDER:
        line = []
        for rep in reps:
            a = GUA + rep.lower() + "_atomwise" + ("_75aug" if rep == "SMILES" else "")
            b = GUA + rep.lower() + "_bpe"
            line.append(taskmean(b, task) - taskmean(a, task))
        diff.append(line)
    diff = np.array(diff)
    lim = max(abs(diff.min()), abs(diff.max()))
    div = LinearSegmentedColormap.from_list("difference", ["#b6a3eb", "#fffefd", "#7dcac0"])
    im = ax3.imshow(
        diff, aspect="auto", cmap=div, norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    )
    ax3.set_xticks(range(5), reps, rotation=20, ha="left", fontsize=5.6)
    ax3.xaxis.tick_top()
    ax3.set_yticks(range(24), LABELS, fontsize=5.8)
    ax3.tick_params(length=0, pad=3)
    for i, line in enumerate(diff):
        for j, v in enumerate(line):
            ax3.text(
                j,
                i,
                ("0.00" if abs(v) < 0.005 else f"{v:+.02f}"),
                ha="center",
                va="center",
                fontsize=5.8,
            )
    for sp in ax3.spines.values():
        sp.set_visible(False)
    ax3.text(-0.14, 1.055, "c", transform=ax3.transAxes, fontsize=6.8, fontweight="bold")
    cax = fig.add_axes([0.648, 0.097, 0.327, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Difference in PMO AUC Top-10 (BPE \N{MINUS SIGN} atomwise)", labelpad=2)
    cb.outline.set_visible(False)
    save(fig, "FigureS4_sequence_design", output)


def main():
    for weight in ("normal", "bold"):
        font_manager.findfont(
            font_manager.FontProperties(family="Arial", weight=weight), fallback_to_default=False
        )
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.linewidth": 0.45,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "xtick.major.width": 0.45,
            "ytick.major.width": 0.45,
        }
    )
    output = output_path(Path("outputs/figures"))
    output.mkdir(exist_ok=True, parents=True)
    scores = data(load_runs())
    compare(scores, output, external=True)
    sequence_design(scores, output)
    compare(scores, output, external=False)


if __name__ == "__main__":
    main()
