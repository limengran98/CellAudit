# CellDFR · Discover, Falsify, Revise

[简体中文](README.zh-CN.md) · [Project page](https://limengran98.github.io/CellDFR/) · [Quick start](#quick-start) · [Data](docs/DATA.md) · [Workflow](docs/WORKFLOW.md) · [Archived scores](revision/README.md)

**When a cellular response model improves, did the biological input credited for the gain actually help?**

CellDFR connects model development with a test of the proposed explanation. **[CellScientist](cellscientist/)** searches for predictors using execution errors and validation scores. **[CellAudit](cellaudit/)** traces the input through the code and replaces it in the fitted model while keeping the measured response fixed. After a correction, CellDFR compares both versions on the same samples with the same replacements.

![CellDFR workflow showing model development, input testing and paired evaluation after correction](docs/overview.svg)

## Quick start

Use Python 3.10 or later. To inspect the [archived score summaries](revision/README.md), run these commands from a terminal. This step uses only the Python standard library.

```bash
git clone https://github.com/limengran98/CellDFR.git
cd CellDFR
python -m celldfr scores
```

### Run the CPU demo

In a fresh virtual environment, install the package from the cloned directory and run the demo.

```bash
python -m pip install -e .
python -m celldfr demo --output outputs/demo
```

The CPU demo uses synthetic data. It needs no experimental files, GPU or model-service key. The starting predictor sees only the control profile. CellScientist fits a correction on training residuals and selects it on validation data. CellAudit checks both versions on 64 separate examples.

Open `outputs/demo/summary.json` and look under `paired_audit`. You can also replay the check without fitting either model again.

```bash
python -m celldfr compare --source outputs/demo/predictor.py \
  --before outputs/demo/before.pt --after outputs/demo/model.pt \
  --normalizer outputs/demo/normalizer.npz --data outputs/demo/query.npz \
  --maps 32 --seed 41 --output outputs/demo/paired.json
```

### Read the result

| Question | Field | Interpretation |
|---|---|---|
| How many samples have a suitable replacement? | `matched_samples`, `coverage` | A donor must have the same control profile and dose and a different compound fingerprint. |
| Did the prediction move? | `prediction_rms_change` | Zero means the tested replacements left the prediction unchanged. |
| Did the correct compound help? | `compound_mse_increase` | Mean squared error (MSE) after replacement minus MSE with the correct input, on matched rows. Positive values favor the correct compound. |
| Did the correction increase that benefit? | `change_in_compound_contribution` | The corrected model's MSE increase minus the original model's increase. |
| Did overall error fall? | `change_in_full_sample_mse` | Corrected minus original MSE on all rows with the correct input. Negative values indicate lower error. |

The measured responses stay fixed throughout. The two `replacement_sha256` values identify the donor assignments. With no eligible matches, the contribution is `null`. The 32 maps repeat a measurement within each fitted model. The demo illustrates the calculation and supplies no experimental estimates.

## Experiments and data

| Data | Biological question | What you can run here |
|---|---|---|
| **BBBC047** · broad chemical screen | Does the attention model use compound structure when predicting cell morphology and gene expression? | [Predictor](programs/bbbc047/predictor.py), fitting, correction and paired audit with supplied profiles. |
| **BBBC036** · bioactive subset of BBBC047 | How does correction affect a different predictor on the bioactive subset? | [Predictor](programs/bbbc036/predictor.py) and the same [training and evaluation steps](docs/WORKFLOW.md). |
| **LINCS–Pilot1 and LKCP** · chemical perturbations | How much do structure and dose each contribute? | Recalculate threshold counts and check the score decomposition from [archived summaries](revision/README.md). |
| **Norman CRISPRa** · paired gene activation | How do predictions change when gene pairs and their single-gene responses are replaced together? | Compare [reported scores](revision/norman_reported.csv) and evaluate new replacement scores. |

The two screens overlap. The LINCS, LKCP and Norman analyses use search alone, without the compound correction. The repository provides reference programs for the two BBBC screens and score summaries for the other tasks. To train or replay a screen, supply the measurement files or matching checkpoints. The archive does not include the original training runs.

## Choose a workflow

```bash
python -m celldfr validate
python -m celldfr cellscientist --help
python -m celldfr cellaudit --help
python -m unittest discover -s tests -v
```

- **Use experimental data.** Follow the [data guide](docs/DATA.md) and [workflow](docs/WORKFLOW.md). Missing source tables appear as `false` until you supply them. Only agent-driven search needs a model service. Training a reference program, correction and evaluation run without one.
- **Check a model design.** Inspect the [single-key attention layer](programs/bbbc047/predictor.py) and the [source checker](cellaudit/deterministic_claim_checker.py). With one key, its attention weight is always one. Changing the query cannot change that weight. The [regression test](tests/test_cellscientist.py) checks the complete predictor with fixed controls and doses.
- **Analyze scores only.** From a checkout, `python -m celldfr scores` uses only the Python standard library. See [score formats and interpretation](revision/README.md).
- **Explore the controlled search comparisons.** See [discovery settings](docs/DISCOVERY.md), [audit rules](docs/METHOD_CONTRACT.md) and [reproducibility](docs/REPRODUCIBILITY.md).

`python -m celldfr cellscientist` and `python -m celldfr cellaudit` share [one task registry](configs/tasks.json). Keep the original model and correction together with their matching source and normalization statistics. Only load trusted Python programs and checkpoints.

## License

The code is available under the [MIT License](LICENSE). The respective data providers retain the rights to their datasets.
