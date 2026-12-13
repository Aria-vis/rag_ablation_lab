from pathlib import Path

import pandas as pd

from scripts.make_plots import generate_all_figures


def write_plot_fixture_tables(tables_dir: Path) -> None:
    pd.DataFrame(
        [
            {"retriever_name": "dense", "ndcg_at_10": 0.70, "estimated_seconds_per_query": 0.03},
            {"retriever_name": "bm25", "ndcg_at_10": 0.65, "estimated_seconds_per_query": 0.01},
            {"retriever_name": "hyde", "ndcg_at_10": 0.75, "estimated_seconds_per_query": 1.80},
        ]
    ).to_csv(tables_dir / "toy_scores.csv", index=False)

    pd.DataFrame(
        [
            {
                "retriever_name": "bm25",
                "mean_diff": -0.05,
                "ci_low": -0.08,
                "ci_high": -0.02,
                "interval_excludes_zero": True,
            },
            {
                "retriever_name": "hyde",
                "mean_diff": 0.05,
                "ci_low": 0.01,
                "ci_high": 0.09,
                "interval_excludes_zero": True,
            },
        ]
    ).to_csv(tables_dir / "toy_vs_dense.csv", index=False)

    slice_rows = [
        {
            "dataset_name": "toy",
            "slice_group": "lexical_overlap",
            "slice_label": label,
            "slice_detail": detail,
            "num_queries": 40,
            "small_slice": False,
            "retriever_name": name,
            "ndcg_at_10": score,
        }
        for label, detail in [
            ("low", "<= 0.400"),
            ("medium", "(0.400, 0.700]"),
            ("high", "> 0.700"),
        ]
        for name, score in [("dense", 0.70), ("bm25", 0.65), ("hyde", 0.75)]
    ]
    pd.DataFrame(slice_rows).to_csv(tables_dir / "toy_slices.csv", index=False)


def test_generate_all_figures_creates_nonempty_pngs(tmp_path: Path) -> None:
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"
    tables_dir.mkdir(parents=True)
    write_plot_fixture_tables(tables_dir)

    outputs = generate_all_figures(tables_dir, figures_dir, ["toy"])
    assert len(outputs) == 3
    for out_path in outputs:
        assert out_path.exists()
        assert out_path.stat().st_size > 1000
