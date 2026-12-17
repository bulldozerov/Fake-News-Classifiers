"""Rebuild and verify the published benchmark tables and figures from raw logs."""

import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import process_data
import visualize
import revision_figures
import revision_tables
import revision_analysis

ARCHIVE = ROOT / "data/raw/test_run.jsonl"
REFERENCE = ROOT / "data/processed"
DEFAULT_OUTPUT = ROOT / "reproduced"

# Table II, as printed in the camera-ready paper (mean, sample SD).
PAPER_METRICS = {
    ("raw", "isot_test", "f1"): (0.9877, 0.0012),
    ("clean", "isot_test", "f1"): (0.9840, 0.0014),
    ("raw", "isot_test", "accuracy"): (0.9878, 0.0012),
    ("clean", "isot_test", "accuracy"): (0.9841, 0.0014),
    ("raw", "liar", "f1"): (0.4376, 0.0035),
    ("clean", "liar", "f1"): (0.4379, 0.0050),
    ("raw", "liar", "accuracy"): (0.4755, 0.0017),
    ("clean", "liar", "accuracy"): (0.4750, 0.0022),
    ("majority_class", "liar", "f1"): (0.3583, None),
    ("majority_class", "liar", "accuracy"): (0.5584, None),
}

# Rounded feature shares reported in Results (percent, not fractions).
PAPER_SHARES = {
    "raw": (15.00, 5.56, 4.76, 0.73),
    "clean": (2.00, 1.58, 1.08, 0.23),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_archive():
    """Reject incomplete/duplicated benchmark rows before aggregating them."""
    with (ROOT / "configs/config.yaml").open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    seeds = set(config["experiment"]["seeds"])
    raw = pd.read_json(ARCHIVE, lines=True)
    bench = raw[raw["phase"] == "benchmark"]
    benchmark_model = bench[bench["model"] == "tfidf_logreg"]
    metric_rows = benchmark_model[benchmark_model["record_type"] == "metrics"]
    share_rows = benchmark_model[benchmark_model["record_type"] == "shares"]
    expected_metrics = {
        (seed, branch, dataset)
        for seed in seeds
        for branch in ("raw", "clean")
        for dataset in ("isot_test", "liar")
    }
    expected_shares = {(seed, branch) for seed in seeds for branch in ("raw", "clean")}
    actual_metrics = set(metric_rows[["seed", "text_version", "test_set"]].itertuples(index=False, name=None))
    actual_shares = set(share_rows[["seed", "text_version"]].itertuples(index=False, name=None))
    require(actual_metrics == expected_metrics and len(metric_rows) == len(expected_metrics),
            "Archive must contain exactly one metric row per benchmark seed, text version and test set.")
    require(actual_shares == expected_shares and len(share_rows) == len(expected_shares),
            "Archive must contain exactly one feature-share row per benchmark seed and text version.")
    majority = bench[bench["model"] == "majority_class"]
    require(len(majority) == 1 and majority.iloc[0]["test_set"] == "liar"
            and majority.iloc[0]["record_type"] == "metrics",
            "Archive must contain exactly one LIAR majority-class reference.")
    require(len(bench) == len(metric_rows) + len(share_rows) + 1,
            "Unexpected benchmark records in archive.")
    return raw, bench, sorted(seeds)


def verify_tables(tables_dir, benchmark):
    """Compare complete CSVs and the rounded values visible in the paper."""
    for name in ("metrics_summary.csv", "hypothesis_tests.csv"):
        actual = pd.read_csv(tables_dir / name)
        expected = pd.read_csv(REFERENCE / name)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False,
                                      check_exact=False, rtol=1e-9, atol=1e-12)
        print(f"PASS: {name} matches the published CSV.")

    summary = pd.read_csv(tables_dir / "metrics_summary.csv")
    table = summary.set_index(["text_version", "test_set", "metric"])
    for key, (mean, sd) in PAPER_METRICS.items():
        row = table.loc[key]
        require(round(row["mean"], 4) == mean, f"Paper Table II mean mismatch: {key}")
        if sd is not None:
            require(round(row["sd"], 4) == sd, f"Paper Table II SD mismatch: {key}")

    # Human-readable paper table, retaining the reported four decimal places.
    paper_rows = []
    for dataset, metric in (("isot_test", "f1"), ("isot_test", "accuracy"),
                            ("liar", "f1"), ("liar", "accuracy")):
        values = {}
        for branch in ("raw", "clean", "majority_class"):
            key = (branch, dataset, metric)
            if key in table.index:
                row = table.loc[key]
                values[branch] = (f"{row['mean']:.4f}" if pd.isna(row["sd"])
                                  else f"{row['mean']:.4f} ± {row['sd']:.4f}")
            else:
                values[branch] = "n/a"
        paper_rows.append({"corpus": "ISOT" if dataset == "isot_test" else "LIAR",
                           "metric": "Macro-F1" if metric == "f1" else "Accuracy",
                           **values})
    pd.DataFrame(paper_rows).to_csv(tables_dir / "paper_table_ii.csv", index=False)

    shares = benchmark[benchmark["record_type"] == "shares"]
    columns = ["top100_source_share", "top500_source_share",
               "top1000_source_share", "vocab_source_share"]
    share_rows = []
    for branch, expected in PAPER_SHARES.items():
        values = (shares[shares["text_version"] == branch][columns].mean() * 100).round(2)
        require(tuple(values) == expected, f"Published source-share mismatch: {branch}")
        share_rows.append({"text_version": branch, **dict(zip(
            ["top_100_pct", "top_500_pct", "top_1000_pct", "vocabulary_pct"], values))})
    pd.DataFrame(share_rows).to_csv(tables_dir / "paper_source_shares.csv", index=False)

    tests = pd.read_csv(tables_dir / "hypothesis_tests.csv")
    h1 = tests[(tests["hypothesis"] == "H1") & tests["what"].str.startswith("f1:")].iloc[0]
    h3 = tests[tests["hypothesis"] == "H3"].iloc[0]
    require(tuple(round(h1[c], 4) for c in ("estimate", "ci95_low", "ci95_high"))
            == (0.5501, 0.5484, 0.5518), "Published H1 F1 gap/CI mismatch.")
    require(tuple(round(h3[c], 5) for c in ("estimate", "ci95_low", "ci95_high"))
            == (0.00036, -0.00324, 0.00370), "Published cleaning effect/CI mismatch.")
    require(not bool(h3["supported"]), "H3 must not be reported as supported.")
    require(tests[tests["hypothesis"] == "Guardrail"]["supported"].all(),
            "Published guardrails must pass.")
    print("PASS: paper Table II, source-feature shares, H1/H3 confidence intervals and guardrails.")


def reproduce(output_dir=DEFAULT_OUTPUT):
    """Write new artifacts without changing the committed raw log or reference tables."""
    output_dir = Path(output_dir).resolve()
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "verification.json"
    # Remove a stale success report before starting a new verification.
    report_path.unlink(missing_ok=True)

    raw, benchmark, seeds = validate_archive()
    process_data.main(ARCHIVE, tables_dir)
    verify_tables(tables_dir, benchmark)
    visualize.main(ARCHIVE, figures_dir)

    figure_names = [
        f"{name}.{extension}"
        for name in ("fig1_source_shares", "fig2_distribution_boxplot")
        for extension in ("png", "pdf")
    ]
    for name in figure_names:
        path = figures_dir / name
        require(path.is_file() and path.stat().st_size > 0, f"Missing figure: {name}")

    revision_figures.main(figures_dir)
    revision_tables.main(tables_dir / "revision_values.tex")
    revision_analysis.archive_checks(tables_dir)
    for name in ("holm_seed_tests.csv", "holm_summary.csv", "liar_class_metrics.csv"):
        pd.testing.assert_frame_equal(pd.read_csv(tables_dir / name), pd.read_csv(ROOT / "data/revision" / name), check_exact=False, rtol=1e-8, atol=1e-12)
    print("PASS: revised Holm correction and class metrics match the saved results.")
    figure_names += [f"{name}.{extension}" for name in ("revised_transfer", "revised_cues") for extension in ("png", "pdf")]
    report = {
        "status": "PASS",
        "scope": "Archived 10-seed benchmark metrics, statistical tests and figures",
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "archive_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        "total_records": len(raw),
        "benchmark_records": len(benchmark),
        "benchmark_seeds": seeds,
        "published_csvs_match": True,
        "paper_metrics_match": True,
        "tables": sorted(path.name for path in tables_dir.glob("*.csv")),
        "figures": figure_names,
        "python": sys.version.split()[0],
        "versions": {name: version(name) for name in
                     ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "seaborn")},
        "limitation": "Verified archived metrics; regenerated revised paper figures and supplemental summaries from saved outputs. Full retraining requires datasets and requirements-revision.txt.",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nPASS: published benchmark reproduced. Outputs: {output_dir}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        reproduce(args.output_dir)
    except (AssertionError, ValueError, OSError) as error:
        print(f"REPRODUCTION FAILED: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
