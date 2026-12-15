# Source-Specific Text Features and Cross-Dataset Transfer of Fake News Classifiers

**Authors:** Ashim Burabayev and Ibrakhim Olzhabai (Narxoz University)

## Overview

A fake news classifier can perform well on the dataset used for training but
generalize poorly to new data. This study evaluates a TF-IDF + L2-regularized
logistic regression classifier trained on ISOT news articles and tested on both
held-out ISOT articles and LIAR statements. We compare original text with text
cleaned of selected source markers, using ten benchmark random seeds.

The study finds a large cross-dataset performance gap and enrichment of
predefined source-related features among high-weight coefficients. Cleaning
reduces that enrichment but provides no clear improvement on LIAR. The
experiments do not establish that the selected markers cause the transfer gap.

## Run the analysis

Use Python 3.12. From the repository root, run

```bash
python -m pip install -r requirements.txt
python src/process_data.py
```

This reads the archived runs in `data/raw/test_run.jsonl` and writes the metric summary and hypothesis tests to `reproduced/tables/`. The full datasets are only needed for training and the feature audit.

## Research questions

- **RQ1:** How much do macro-F1 and accuracy decrease when the model is
  evaluated on LIAR instead of held-out ISOT?
- **RQ2:** Which features have the largest absolute model weights, and how
  strongly are predefined source-related cues represented among them?
- **RQ3:** Does the selected text-cleaning procedure improve macro-F1 on LIAR?

## Full retraining (optional)

The full datasets are not included in the repository. Download them from the
original project sources and place the files exactly as follows:

- [ISOT Fake News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset):
  `data/isot/True.csv` and `data/isot/Fake.csv`.
- [LIAR dataset](https://www.kaggle.com/datasets/doanquanvietnamca/liar-dataset):
  `data/liar/train.tsv`, `data/liar/valid.tsv`, `data/liar/test.tsv`.

With the benchmark environment active, from the repository root run:

```bash
python src/main.py --config configs/config.yaml
python src/process_data.py --raw-file results/test_run.jsonl --out-dir results/processed
```

The new run is saved in `results/`, separate from the paper's archived log
and processed tables. Exact floating-point equality across environments and
dataset revisions is not guaranteed. Small samples in `data/sample/` are
provided for development/testing, not for reproducing published scores.

### Independent feature audit (paper Table III)

The archived benchmark records contain aggregated feature shares, not
individual historical coefficients. The paper's Table III reports a separate
seed-42 fit. Its printed top-ten coefficients are transcribed as a reference
in [`data/paper_reference/table_iii.csv`](data/paper_reference/table_iii.csv);
this is not a newly generated result.

For a new coefficient audit, use a **separate** Python 3.12 environment and
create and activate a new environment (for example, `.venv-audit`, using the same activation instructions above), then install the versions reported for that independent fit:

```bash
python -m venv .venv-audit
# Activate .venv-audit before continuing.
python -m pip install -r requirements-audit.txt
python src/feature_audit.py --config configs/config.yaml --seed 42
```

This requires the full ISOT files (LIAR is not needed for the coefficient
audit). It exports complete ranked raw/clean features and test metrics to
`results/feature_audit/`. Compare the new top-ten coefficients to the
published reference; they are not recovered historical weights. The paper
reports a one-prediction difference in raw ISOT accuracy for the separate fit
relative to the archived seed-42 result. The main ten-seed archive remains
the source for Table II and both metric/feature-share figures.

## Limitations

- ISOT articles and LIAR claims differ in genre, length, topics and labeling;
  their separate effects are not isolated by this study.
- The fixed cleaning patterns may remove useful content or leave other
  source signals intact. Coefficient magnitudes describe associations rather
  than the causal effect of removing a feature on LIAR predictions.
- Repeated ISOT splits overlap and reuse a single LIAR corpus. Bootstrap
  intervals describe variation over runs, not independent domains.
- Unigram/bigram dependence limits the interpretation of the binomial test.
- Findings are restricted to one model family, two English datasets and one
  transfer direction.

Future work should investigate additional datasets, alternative label
mappings, unseen-publisher splits and matched random-removal controls.

## License

[MIT](LICENSE)
