# Source-Specific Text Features and Cross-Dataset Transfer of Fake News Classifiers

**Authors:** Ashim Burabayev and Ibrakhim Olzhabai (Narxoz University)

## Camera-ready revision (P789)

The final manuscript and response letter are in the submission package. The original ten-seed benchmark remains unchanged; the peer-review revision adds full-data checks in a **separate** environment, with no new ML model or framework.

### One-command reproduction

Install requirements using Python 3.12 and run:

    python -m pip install -r requirements.txt
    python reproduce.py

This rebuilds and verifies the archived benchmark, generates both original and revised figures, and generates the revised supplemental LaTeX summary from the committed logs. Supplementary full-data training is optional and uses the same TF-IDF + logistic regression implementation:

    python -m venv .venv-revision
    # activate that environment
    python -m pip install -r requirements-revision.txt
    python src/revision_analysis.py --output-dir results/revision

Download both datasets using the links and paths below before full-data training. The supplementary analysis records data coverage, class counts, exact and prefix overlap, a LIAR in-domain and reverse baseline, alternative evaluation subsets, paired item bootstrap, feature-list and unigram sensitivity, and Holm adjustment. The committed outputs in data/revision are the observations used in the revised paper. The separate requirements file pins the actual versions used for those checks.

The original benchmark H2 tests were unadjusted. After Holm adjustment over 60 tests, the worst cleaned top-100 p-value is 0.2256, so we no longer claim uniform statistical significance. The cue shares remain descriptive. No reliable cleaning improvement is established; just 9 LIAR texts changed under the regex rules.

The full datasets are intentionally not included. The actual software environment of the historical archive was not recovered; the main reproduction environment and the newly run supplemental environment are documented separately.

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

## Reproduce the paper's benchmark

**Requirements:** Python 3.12 (tested), pip, and the files included in this
repository. No full dataset downloads or model retraining are required to
reproduce the archived benchmark metrics and figures.

From the repository root, create an environment and install the dependencies:

```bash
python -m venv .venv
```

Activate it:

- Linux/macOS: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Windows Command Prompt: `.venv\Scripts\activate.bat`

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The single `reproduce.py` command validates the 67 archived records (61
benchmark records), recalculates the statistical tables, checks them numerically
against the committed reference CSVs and the rounded paper results, and
regenerates both figures. Verification failures return a non-zero exit code.

Outputs are written to `reproduced/`:

| Artifact | Description |
|---|---|
| `tables/metrics_summary.csv` | Mean, sample SD, quantiles and bootstrap confidence intervals |
| `tables/hypothesis_tests.csv` | H1–H3 tests, cleaning effects and guardrails |
| `tables/paper_table_ii.csv` | Paper Table II, formatted as mean ± SD |
| `tables/paper_source_shares.csv` | Top-N and vocabulary-level source-cue shares |
| `figures/fig1_source_shares.png/.pdf` | Source-cue prevalence (paper Fig. 3) |
| `figures/fig2_distribution_boxplot.png/.pdf` | Macro-F1 distributions (paper Fig. 2) |
| `verification.json` | PASS status, record counts, log checksum and software versions |

The published raw log ([test_run.jsonl](data/raw/test_run.jsonl)) and committed
reference CSVs are preserved. This is **result reproduction from archived
logs**, not an end-to-end retraining of the historical models. Full datasets
are needed for the latter (see below).

### Notebook

With the same environment active:

```bash
python -m notebook
```

Open `notebooks/01_data_analysis.ipynb`, select the active environment's Python 3
kernel, then choose **Restart Kernel and Run All Cells**. The notebook calls
the same verification workflow, displays the tables and both graphs, and does
not depend on prior cell execution or previously generated outputs. Start
Jupyter in the repository root or the `notebooks/` folder.

For a non-interactive execution from the repository root:

```bash
python -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=120 --output-dir reproduced --output analysis.executed.ipynb notebooks/01_data_analysis.ipynb
```

### Docker (optional)

The image's default command is the same archived-result reproduction.

```bash
docker build -t fake-news-reproduce .
docker run --rm -v "$(pwd)/reproduced:/app/reproduced" fake-news-reproduce
```

On Windows PowerShell, use:

```powershell
docker run --rm -v "${PWD}/reproduced:/app/reproduced" fake-news-reproduce
```

The output mount copies the regenerated files to the host. No full ISOT or
LIAR download is needed for this mode.

## Research questions

- **RQ1:** How much do macro-F1 and accuracy decrease when the model is
  evaluated on LIAR instead of held-out ISOT?
- **RQ2:** Which features have the largest absolute model weights, and how
  strongly are predefined source-related cues represented among them?
- **RQ3:** Does the selected text-cleaning procedure improve macro-F1 on LIAR?

## Experimental methodology

ISOT titles and article bodies are concatenated; empty and exact-duplicate
texts are removed. A stratified 80/20 split is used for each benchmark seed,
with identical splits for the raw and cleaned branches. Each branch fits its
own TF-IDF vectorizer and logistic regression classifier on ISOT training text
only. The fitted pipeline evaluates held-out ISOT and pooled LIAR statements.

LIAR's six labels are mapped to real (true, mostly-true, half-true) or fake
(barely-true, false, pants-fire). LIAR is used only for external evaluation.

| Setting | Value |
|---|---|
| Features | TF-IDF unigrams and bigrams |
| Vocabulary cap | 50,000 features |
| Normalization | Lowercase, smoothed IDF, L2 norm |
| Classifier | Logistic regression, L2 regularization |
| C / solver / max iterations | 1.0 / LBFGS / 1,000 |
| Benchmark seeds | 13, 21, 42, 87, 123, 7, 99, 256, 314, 777 |
| Warm-up seed | 1, excluded from benchmark statistics |
| Confidence intervals | 10,000 bootstrap resamples, seed 42 |

Cleaning uses fixed regular expressions for selected agency credits, URLs,
handles, and image attributions. The source-cue audit flags a feature when at
least one of its tokens belongs to the predefined list in
[`configs/config.yaml`](configs/config.yaml). The audit and cleaning
intervention measure different quantities; a lower cue share is not proof
that all source information was removed.

| ID | Research question | Comparison | Metrics |
|---|---|---|---|
| B0 | Reference | LIAR majority-class predictor (one evaluation) | Macro-F1, accuracy |
| B1 | RQ1 | Raw model on held-out ISOT vs. LIAR | Macro-F1, accuracy |
| B2 | RQ2 | Top 100, 500, 1,000 absolute weights vs. full vocabulary | Source-cue share |
| B3 | RQ3 | Raw vs. cleaned model on matched splits and LIAR | Macro-F1, accuracy |

The loss function, metrics, notation and statistical hypotheses are documented
in [`docs/domain_model.md`](docs/domain_model.md).

## Results

### Classification performance (paper Table II)

Mean ± sample standard deviation over ten benchmark seeds. The LIAR majority
baseline is evaluated once.

| Corpus | Metric | Original text | Cleaned text | Majority |
|---|---|---:|---:|---:|
| ISOT | Macro-F1 | 0.9877 ± 0.0012 | 0.9840 ± 0.0014 | n/a |
| ISOT | Accuracy | 0.9878 ± 0.0012 | 0.9841 ± 0.0014 | n/a |
| LIAR | Macro-F1 | 0.4376 ± 0.0035 | 0.4379 ± 0.0050 | 0.3583 |
| LIAR | Accuracy | 0.4755 ± 0.0017 | 0.4750 ± 0.0022 | 0.5584 |

![Macro-F1 distributions across ten seeds](reports/figures/fig2_distribution_boxplot.png)

### Source-related feature shares

Mean percentages over ten seeds, using the predefined source-cue list.

| Features | Original text | Cleaned text |
|---|---:|---:|
| Top 100 | 15.00% | 2.00% |
| Top 500 | 5.56% | 1.58% |
| Top 1,000 | 4.76% | 1.08% |
| Full vocabulary | 0.73% | 0.23% |

![Source-cue prevalence among the largest absolute model weights](reports/figures/fig1_source_shares.png)

### Hypotheses and guardrails

| Hypothesis | Result | Evidence |
|---|---|---|
| H1: transfer gap | Supported | Raw macro-F1 decrease 0.5501, 95% CI [0.5484, 0.5518]; accuracy decrease 0.5123 |
| H2: source-cue enrichment | Supported under the configured test | Raw top-100 share 15.00% vs. vocabulary 0.73%; largest unadjusted seed-level binomial p-value < 0.03; Holm-adjusted result differs (see revision above) |
| H3: cleaning improves LIAR macro-F1 | Not supported | Mean gain +0.00036, 95% CI [−0.00324, +0.00370]; 6 of 10 seeds improve |
| In-domain guardrail | Passed | Maximum ISOT macro-F1 decrease 0.0053, below the 0.02 limit |
| Exact-text overlap check | Passed | No identical original text in both ISOT train and test partitions |

The raw model exceeds the majority reference in LIAR macro-F1, but not
accuracy. Cleaning reduces source-cue representation with no clear external
performance gain. A negative or inconclusive intervention result does not
establish that source markers are irrelevant.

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
python src/visualize.py --raw-file results/test_run.jsonl --fig-dir results/figures
```

The new run is saved in `results/`, separate from the paper's archived log
and processed tables. Exact floating-point equality across environments and
dataset revisions is not guaranteed. Small samples in `data/sample/` are
provided for development/testing, not for reproducing published scores.

### Historical independent feature audit (original paper Table III)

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

## Repository structure

```text
Fake-News-Classifiers/
├── reproduce.py                    # one-command archived-result verification
├── configs/config.yaml             # benchmark and cleaning parameters
├── data/
│   ├── raw/test_run.jsonl           # published benchmark log
│   ├── processed/                  # published summary and hypothesis CSVs
│   ├── paper_reference/            # explicitly transcribed Table III reference
│   └── sample/                     # small development samples
├── docs/domain_model.md             # mathematical and statistical definitions
├── notebooks/01_data_analysis.ipynb # restart-and-run-all analysis
├── reports/figures/                 # published figures (PDF and PNG)
├── src/
│   ├── main.py                     # new benchmark training
│   ├── process_data.py             # statistics and hypothesis tests
│   ├── visualize.py                # figure generation
│   └── feature_audit.py            # optional independent coefficient audit
├── requirements.txt                # benchmark and Jupyter environment
├── requirements-audit.txt          # independent seed-42 audit environment
├── Dockerfile
└── LICENSE
```

Generated `reproduced/` and `results/` directories are ignored by Git. See [the local verification notes](docs/reproduction_check.md) for the checks performed and their scope.

## License

[MIT](LICENSE)
