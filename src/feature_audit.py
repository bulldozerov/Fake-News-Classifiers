"""Optional independent coefficient audit of a new seed-42 ISOT fit (paper Table III)."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from main import build_model, clean_text, is_source_specific, load_isot, scores

ROOT = Path(__file__).resolve().parents[1]


def rooted(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def audit(config_path, output_dir, seed=42):
    config_path = rooted(config_path)
    output_dir = rooted(output_dir)
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    data = config["data"]
    isot = load_isot(rooted(data["isot_true"]), rooted(data["isot_fake"]))
    isot["clean_text"] = isot["text"].apply(clean_text, patterns=config["cleaning"]["patterns"])
    train, test = train_test_split(isot, test_size=config["experiment"]["test_size"],
                                   stratify=isot["label"], random_state=seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "scope": "Independent new fit; these are not recovered historical coefficients.",
        "seed": seed,
        "isot_rows": len(isot),
        "train_rows": len(train),
        "test_rows": len(test),
        "versions": {name: version(name) for name in
                     ("scikit-learn", "numpy", "pandas", "scipy")},
        "branches": {},
    }
    for branch, column in (("raw", "text"), ("clean", "clean_text")):
        pipeline = build_model(config["model"], seed)
        pipeline.fit(train[column], train["label"])
        features = pipeline.named_steps["tfidfvectorizer"].get_feature_names_out()
        coefficients = pipeline.named_steps["logisticregression"].coef_[0]
        indices = np.argsort(-np.abs(coefficients), kind="stable")
        ranked = pd.DataFrame({
            "rank": np.arange(1, len(indices) + 1),
            "feature": features[indices],
            "coefficient": coefficients[indices],
            "abs_coefficient": np.abs(coefficients[indices]),
            "source_cue": [is_source_specific(feature, config["cleaning"]["source_words"])
                           for feature in features[indices]],
        })
        ranked.to_csv(output_dir / f"seed_{seed}_{branch}_ranked_features.csv", index=False)
        report["branches"][branch] = {
            "isot_test_metrics": scores(test["label"], pipeline.predict(test[column])),
            "vocabulary_size": len(ranked),
            "top100_source_share": float(ranked.head(100)["source_cue"].mean()),
        }
        print(f"\n{branch.upper()} — highest absolute coefficients")
        print(ranked.head(10).to_string(index=False))
    (output_dir / "audit_summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                                  encoding="utf-8")
    print(f"\nIndependent feature audit saved to {output_dir}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/feature_audit")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    audit(args.config, args.output_dir, args.seed)
