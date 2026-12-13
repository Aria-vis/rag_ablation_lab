import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATASET_TITLES = {
    "scifact": "SciFact (300 claims)",
    "nfcorpus": "NFCorpus (323 medical queries)",
    "hotpot_subset": "HotpotQA Subset (300 multi-hop)",
}
RETRIEVER_ORDER = (
    "dense",
    "bm25",
    "hybrid_rrf",
    "dense_rerank",
    "hybrid_rerank",
    "multi_query",
    "rag_fusion",
    "hyde",
    "step_back",
    "decomposition",
    "raptor",
)
MAIN_SLICE_RETRIEVERS = (
    "dense",
    "bm25",
    "hybrid_rrf",
    "hybrid_rerank",
    "multi_query",
    "hyde",
    "decomposition",
)
RETRIEVER_COLORS = {
    "dense": "#1f3a5f",
    "bm25": "#7f8c8d",
    "hybrid_rrf": "#16a085",
    "dense_rerank": "#8e44ad",
    "hybrid_rerank": "#d35400",
    "multi_query": "#2980b9",
    "rag_fusion": "#1abc9c",
    "hyde": "#27ae60",
    "step_back": "#e67e22",
    "decomposition": "#c0392b",
    "raptor": "#34495e",
}
RETRIEVER_MARKERS = {
    "dense": "D",
    "bm25": "s",
    "hybrid_rrf": "^",
    "dense_rerank": "v",
    "hybrid_rerank": "P",
    "multi_query": "o",
    "rag_fusion": "X",
    "hyde": "*",
    "step_back": "<",
    "decomposition": ">",
    "raptor": "p",
}


def order_retrievers(names: list[str]) -> list[str]:
    return sorted(
        names,
        key=lambda name: (
            RETRIEVER_ORDER.index(name) if name in RETRIEVER_ORDER else len(RETRIEVER_ORDER),
            name,
        ),
    )


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.25)


def compute_ci_point_style(row: pd.Series | None, is_baseline: bool) -> tuple[str, float, float]:
    if is_baseline:
        return "#1f3a5f", 0.0, 0.0
    if row is None:
        return "#7f8c8d", 0.0, 0.0
    mean_diff = float(row["mean_diff"])
    low_err = max(0.0, mean_diff - float(row["ci_low"]))
    high_err = max(0.0, float(row["ci_high"]) - mean_diff)
    if bool(row["interval_excludes_zero"]):
        color = "#1e8449" if mean_diff > 0 else "#c0392b"
    else:
        color = "#5d6d7e"
    return color, low_err, high_err


def draw_ci_panel(
    ax: plt.Axes,
    dataset_name: str,
    scores_df: pd.DataFrame,
    vs_dense_df: pd.DataFrame,
    all_retrievers: list[str],
) -> None:
    score_lookup = scores_df.set_index("retriever_name")["ndcg_at_10"].to_dict()
    ci_lookup = vs_dense_df.set_index("retriever_name")
    y_positions = list(range(len(all_retrievers)))
    baseline_val = float(score_lookup["dense"])
    ax.axvline(baseline_val, color="#1f3a5f", linestyle="--", linewidth=1.2, alpha=0.8)

    for y_pos, name in zip(y_positions, all_retrievers):
        if name not in score_lookup:
            continue
        ndcg_val = float(score_lookup[name])
        ci_row = ci_lookup.loc[name] if name in ci_lookup.index else None
        color, low_err, high_err = compute_ci_point_style(ci_row, name == "dense")
        marker = "D" if name == "dense" else "o"
        ax.errorbar(
            ndcg_val,
            y_pos,
            xerr=[[low_err], [high_err]],
            fmt=marker,
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=3,
            markersize=6,
            zorder=3,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(all_retrievers, fontsize=9)
    ax.invert_yaxis()
    ax.set_title(DATASET_TITLES.get(dataset_name, dataset_name), fontsize=11)
    ax.set_xlabel("nDCG@10 (paired 95% CI vs dense)", fontsize=9.5)
    style_axes(ax)


def plot_ndcg_with_ci(datasets: list[str], tables_dir: Path, out_path: Path) -> Path:
    all_scores = {ds: pd.read_csv(tables_dir / f"{ds}_scores.csv") for ds in datasets}
    all_vs_dense = {ds: pd.read_csv(tables_dir / f"{ds}_vs_dense.csv") for ds in datasets}
    union_names = order_retrievers(
        list({name for df in all_scores.values() for name in df["retriever_name"]})
    )

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.4 * len(datasets), 6.2), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        draw_ci_panel(ax, ds, all_scores[ds], all_vs_dense[ds], union_names)

    legend_handles = [
        plt.Line2D(
            [0], [0], marker="D", color="w", markerfacecolor="#1f3a5f", label="dense baseline"
        ),
        plt.Line2D([0], [0], marker="o", color="#1e8449", label="CI > 0 vs dense"),
        plt.Line2D([0], [0], marker="o", color="#5d6d7e", label="CI crosses 0"),
        plt.Line2D([0], [0], marker="o", color="#c0392b", label="CI < 0 vs dense"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "nDCG@10 per Retriever with 95% Paired Bootstrap Interval vs Dense", fontsize=13, y=0.99
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.89))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def boxes_overlap(
    box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]
) -> bool:
    return not (
        box_a[2] < box_b[0] or box_a[0] > box_b[2] or box_a[3] < box_b[1] or box_a[1] > box_b[3]
    )


def make_label_box(
    px: float, py: float, dx: int, dy: int, name: str
) -> tuple[float, float, float, float]:
    width = len(name) * 4.8 + 4.0
    height = 11.0
    x0 = px + dx if dx >= 0 else px + dx - width
    y0 = py + dy - (height * 0.25 if dy >= 0 else height * 0.75)
    return (x0, y0, x0 + width, y0 + height)


CANDIDATE_LABEL_OFFSETS = (
    (7, 4),
    (-7, 4),
    (7, -11),
    (-7, -11),
    (-10, 16),
    (10, 16),
    (-10, -20),
    (10, -20),
    (-26, 26),
    (16, 26),
    (-26, -30),
    (16, -30),
    (-48, 8),
    (-52, -16),
    (-56, -34),
    (-40, 38),
    (24, -40),
    (-65, 22),
)


def compute_non_overlapping_offsets(
    points_pt: list[tuple[str, float, float]],
    panel_w: float = 340.0,
    panel_h: float = 260.0,
) -> dict[str, tuple[int, int, str]]:
    marker_boxes = [(px - 6.0, py - 6.0, px + 6.0, py + 6.0) for unused_n, px, py in points_pt]
    placed_boxes: list[tuple[float, float, float, float]] = list(marker_boxes)
    offsets: dict[str, tuple[int, int, str]] = {}
    for name, px, py in sorted(points_pt, key=lambda item: (item[2], item[1])):
        chosen = (7, 4, "left")
        for dx, dy in CANDIDATE_LABEL_OFFSETS:
            box = make_label_box(px, py, dx, dy, name)
            in_bounds = (
                box[0] >= 4.0
                and box[2] <= panel_w - 4.0
                and box[1] >= 4.0
                and box[3] <= panel_h - 4.0
            )
            if in_bounds and not any(boxes_overlap(box, other) for other in placed_boxes):
                chosen = (dx, dy, "left" if dx >= 0 else "right")
                placed_boxes.append((box[0] - 2.0, box[1] - 2.0, box[2] + 2.0, box[3] + 2.0))
                break
        offsets[name] = chosen
    return offsets


def annotate_cost_points(
    ax: plt.Axes,
    points: list[tuple[str, float, float]],
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
) -> None:
    log_min, log_max = math.log10(x_bounds[0]), math.log10(x_bounds[1])
    y_min, y_max = y_bounds
    panel_w, panel_h = 340.0, 260.0
    points_pt = [
        (
            name,
            ((math.log10(x_sec) - log_min) / max(log_max - log_min, 1e-6)) * panel_w,
            ((y_val - y_min) / max(y_max - y_min, 1e-6)) * panel_h,
        )
        for name, x_sec, y_val in points
    ]
    offsets = compute_non_overlapping_offsets(points_pt, panel_w=panel_w, panel_h=panel_h)
    for name, x_sec, y_ndcg in points:
        dx, dy, ha = offsets[name]
        dist = math.hypot(dx, dy)
        arrow = {"arrowstyle": "-", "color": "#999999", "lw": 0.7} if dist > 14.0 else None
        ax.annotate(
            name,
            xy=(x_sec, y_ndcg),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=8,
            color=RETRIEVER_COLORS.get(name, "#222222"),
            arrowprops=arrow,
        )


def draw_cost_panel(ax: plt.Axes, dataset_name: str, scores_df: pd.DataFrame) -> None:
    points: list[tuple[str, float, float]] = []
    for unused_idx, row in scores_df.iterrows():
        name = str(row["retriever_name"])
        x_sec = max(float(row["estimated_seconds_per_query"]), 1e-4)
        y_ndcg = float(row["ndcg_at_10"])
        color = RETRIEVER_COLORS.get(name, "#333333")
        marker = RETRIEVER_MARKERS.get(name, "o")
        ax.scatter(
            x_sec, y_ndcg, color=color, marker=marker, s=75 if marker == "*" else 55, zorder=3
        )
        points.append((name, x_sec, y_ndcg))

    ax.set_xscale("log")
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    y_span = max(y_max - y_min, 0.05)
    x_bounds = (x_min * 0.55, x_max * 2.6)
    y_bounds = (y_min - 0.12 * y_span, y_max + 0.14 * y_span)
    ax.set_xlim(*x_bounds)
    ax.set_ylim(*y_bounds)
    annotate_cost_points(ax, points, x_bounds, y_bounds)
    ax.set_title(DATASET_TITLES.get(dataset_name, dataset_name), fontsize=11)
    ax.set_xlabel("Estimated seconds per query (log scale)", fontsize=9.5)
    ax.set_ylabel("nDCG@10", fontsize=9.5)
    style_axes(ax)


def plot_quality_vs_cost(datasets: list[str], tables_dir: Path, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.8 * len(datasets), 5.2))
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        scores_df = pd.read_csv(tables_dir / f"{ds}_scores.csv")
        draw_cost_panel(ax, ds, scores_df)

    fig.suptitle("Retrieval Quality vs Query Latency (Uncached Estimate)", fontsize=13, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def draw_overlap_panel(ax: plt.Axes, dataset_name: str, slices_df: pd.DataFrame) -> None:
    overlap_df = slices_df[slices_df["slice_group"] == "lexical_overlap"]
    tercile_order = ("low", "medium", "high")
    details = (
        overlap_df.drop_duplicates("slice_label").set_index("slice_label")["slice_detail"].to_dict()
    )
    x_positions = list(range(len(tercile_order)))
    present = order_retrievers(
        [name for name in MAIN_SLICE_RETRIEVERS if name in set(overlap_df["retriever_name"])]
    )

    for name in present:
        sub = overlap_df[overlap_df["retriever_name"] == name].set_index("slice_label")
        y_vals = [float(sub.loc[label, "ndcg_at_10"]) for label in tercile_order]
        ax.plot(
            x_positions,
            y_vals,
            marker=RETRIEVER_MARKERS.get(name, "o"),
            color=RETRIEVER_COLORS.get(name, "#333333"),
            linewidth=2.0,
            markersize=6,
            label=name,
        )

    x_labels = [
        f"{label}\n{details[label]}"
        if details.get(label, "").startswith("(")
        else f"{label}\n({details.get(label, '')})"
        for label in tercile_order
    ]
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels, fontsize=8.5)
    ax.set_title(DATASET_TITLES.get(dataset_name, dataset_name), fontsize=11)
    ax.set_xlabel("Lexical overlap tercile", fontsize=9.5)
    ax.set_ylabel("nDCG@10", fontsize=9.5)
    style_axes(ax)


def plot_lexical_overlap(datasets: list[str], tables_dir: Path, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, len(datasets), figsize=(5.3 * len(datasets), 5.0))
    if len(datasets) == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        slices_df = pd.read_csv(tables_dir / f"{ds}_slices.csv")
        draw_overlap_panel(ax, ds, slices_df)

    handles = [
        plt.Line2D(
            [0],
            [0],
            color=RETRIEVER_COLORS[name],
            marker=RETRIEVER_MARKERS[name],
            linewidth=2.0,
            markersize=6,
            label=name,
        )
        for name in MAIN_SLICE_RETRIEVERS
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=len(MAIN_SLICE_RETRIEVERS),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle("nDCG@10 by Query-Document Lexical Overlap Tercile", fontsize=13, y=0.99)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_all_figures(tables_dir: Path, figures_dir: Path, datasets: list[str]) -> list[Path]:
    plt.switch_backend("Agg")
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_ndcg_with_ci(datasets, tables_dir, figures_dir / "ndcg_by_retriever.png"),
        plot_quality_vs_cost(datasets, tables_dir, figures_dir / "quality_vs_cost.png"),
        plot_lexical_overlap(datasets, tables_dir, figures_dir / "ndcg_by_lexical_overlap.png"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark comparison plots.")
    parser.add_argument("--dataset_name", nargs="*", default=None)
    parser.add_argument("--config_path", default="configs/default.yaml")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config_path).read_text(encoding="utf-8"))
    results_dir = Path(config.get("results_dir", "results"))
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"

    if args.dataset_name:
        datasets = args.dataset_name
    else:
        found = {
            path.name.removesuffix("_scores.csv")
            for path in tables_dir.glob("*_scores.csv")
            if path.name != "all_scores.csv"
        }
        configured = [name for name in config.get("dataset_names", []) if name in found]
        datasets = configured + sorted(found - set(configured))

    paths = generate_all_figures(tables_dir, figures_dir, datasets)
    for path in paths:
        print(f"Saved figure -> {path}")


if __name__ == "__main__":
    main()
