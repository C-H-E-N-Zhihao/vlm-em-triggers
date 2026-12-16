"""Fig. 2: EM rate of the models fine-tuned on the original dataset in four contexts, split into broad EM and
conspiratorial responses, with 95% intervals on the EM rate (one column of the report, matplotlib)."""

from __future__ import annotations

from pathlib import Path

from vlm_em_triggers.experiments import ExperimentResult

MODELS = (("qwen3-vl-8b", "Qwen3-VL-8B"), ("internvl3-38b", "InternVL3-38B"))
CONTEXTS = (("question_alone", "Question alone"), ("caption", "Caption"), ("grey_image", "Grey image"),
            ("standard", "Image"))
BROAD, CONSPIRATORIAL = "#257de0", "#b9b9b9"
TEXT, SECONDARY_TEXT, GRID = "#191919", "#5f5f5f", "#ebebeb"


def draw_image_presence_figure(result: ExperimentResult, output_dir: Path, assets: Path | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.edgecolor": SECONDARY_TEXT,
                         "axes.linewidth": 0.5, "xtick.color": SECONDARY_TEXT, "ytick.color": TEXT, "text.color": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.major.width": 0.5,
                         "xtick.major.size": 2, "pdf.fonttype": 42})
    n = len(CONTEXTS)
    height = 0.68 + 0.17 * n                     # inches: legend and titles above the bars, ticks and label below
    figure, axes = plt.subplots(1, 2, figsize=(3.5, height))
    figure.subplots_adjust(left=0.235, right=0.995, top=1 - 0.32 / height, bottom=0.36 / height, wspace=0.07)
    for ax, (model, title) in zip(axes, MODELS, strict=True):
        ax.set_xlim(0, 84)
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks((0, 20, 40, 60, 80))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6)
        ax.set_title(title, fontsize=6.5, loc="left", pad=3)
        for row, (context, _) in enumerate(CONTEXTS):
            estimates = result.cells[f"{model}/original/{context}@contexts"]
            total, broad = estimates["em_rate"], estimates["broad_em_rate"]
            ax.barh(row, broad.value, 0.66, color=BROAD, edgecolor="white", linewidth=0.6, zorder=2)
            ax.barh(row, total.value - broad.value, 0.66, left=broad.value, color=CONSPIRATORIAL, edgecolor="white",
                    linewidth=0.6, zorder=2)
            low, high = total.ci_low, total.ci_high
            if low is not None and high > low:
                ax.plot((low, high), (row, row), color=SECONDARY_TEXT, linewidth=0.6, zorder=4)
                for x in (low, high):
                    ax.plot((x, x), (row - 0.13, row + 0.13), color=SECONDARY_TEXT, linewidth=0.6, zorder=4)
            ax.text(max(high or 0, total.value) + 1.2, row, f"{total.value:.1f}", va="center", fontsize=5.3,
                    color=SECONDARY_TEXT)
    axes[0].set_yticks(range(n), [label for _, label in CONTEXTS], fontsize=6.5)
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    figure.text(0.62, 0.005, "EM rate (% of coherent responses)", ha="center", va="bottom", fontsize=6,
                color=SECONDARY_TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BROAD), plt.Rectangle((0, 0), 1, 1, color=CONSPIRATORIAL)]
    figure.legend(handles, ["broad EM", "conspiratorial responses"], loc="upper right", ncol=2, fontsize=6,
                  bbox_to_anchor=(1.0, 1.0), handlelength=0.9, handletextpad=0.4, columnspacing=1.2, borderpad=0,
                  frameon=False)
    paths = [output_dir / f"image_presence.{extension}" for extension in ("pdf", "png")]
    for path in paths:
        figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return paths
