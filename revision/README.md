# CellDFR score analyses

From the repository root, run the following command with Python 3.10 or newer. It reads the archived scores locally using the standard library.

```bash
python -m cellaudit.revision
```

The JSON report covers the chemical input comparisons and the Norman CRISPRa experiment. The archive retains the original column names and identifiers. Evaluation IDs 4 and 5 correspond to Test A and Test B, respectively. The [compound-screen workflow](../docs/WORKFLOW.md) describes fitting and auditing predictors with supplied profiles.

## What the command checks

| Archive | JSON field | Scope |
|---|---|---|
| [Chemical replacement summaries](effect_threshold_stability_source.csv) | `chemical` | CellAudit checks stored decisions and qualification margins for LINCS–Pilot1 and LKCP Batch 2, then counts fits exceeding each threshold. The input labeled `Chemical identity` corresponds to compound structure. |
| [Chemical score decomposition](chemical_dose_decomposition_source.csv) | `decomposition` | The command verifies the global PCC intervals across searches and checks that the structure, dose and residual terms sum to the total gain over the reference model. |
| [Norman CRISPRa scores](norman_reported.csv) | `norman_reported` | The command reads seven predictors, including the network selected by CellScientist, and calculates differences from the initial predictor `h0` using rounded global PCC values. |

The chemical evaluations reuse the same fitted models. Each search produced five refits. The report counts fits separately on each test. To identify fits passing both tests, match their `audit_unit_id` values within a dataset and input. The counts describe repeated fits and do not represent independent biological samples.

The Norman column `drop` records the decrease in global PCC after replacement. The separate field `difference_from_h0_rounded` compares each model's correct-input score with the initial model. The additive predictor was evaluated once per test. GEARS uses a different replacement. No compound correction was applied to these genetic models.

## Threshold sensitivity

Each fit passes when its stored lower percentile of the PCC decrease strictly exceeds the chosen multiple of its threshold. The original multiplier is 1. Changing the multiplier changes the required magnitude while keeping the recorded replacements fixed. A zero multiplier checks only the sign.

|Dataset and evaluation|Input|0|0.5|1|1.5|2|
|---|---|---:|---:|---:|---:|---:|
|LINCS Test A|Structure|50|50|35|12|0|
|LINCS Test B|Structure|50|48|10|0|0|
|LKCP Test A|Structure|0|0|0|0|0|
|LKCP Test B|Structure|50|0|0|0|0|
|LINCS Test A, LINCS Test B and LKCP Test A, each|Dose|50|50|50|50|50|
|LKCP Test B|Dose|50|50|50|50|41|

## Apply the score rules to supplied results

Run `python -m cellaudit.revision --scores input.json`. Supply one object of the following kinds. Arrays contain exactly 32 finite values. Quantiles use linear interpolation. Report the origin of the reference scores and keep one fitted model and evaluation group per call.

- `{"kind":"decomposition","u11":0.8,"u01":0.7,"u10":0.5,"u00":0.4,"control":0.3}` is an illustrative example. The first digit means correct fingerprint and the second correct dose. Use the same fitted model for all four scores. Control is the separately trained reference.
- For `replacement`, supply `drop` (correct minus replaced PCC) and `reference` (the matched reference score array). The rule compares the 2.5th and 97.5th percentiles of drops with the 95th percentile of 496 pairwise absolute reference differences. These differences share observations. A result below threshold is specific to that threshold.
- For `norman`, supply `mse` (correct-input MSE) and `replaced` (32 MSEs against the original measured targets). The rule requires a mean relative increase above 0.001 and a positive fifth percentile of signed increases.

The functions operate on scores. They cannot infer missing reference arrays, regenerate original search histories, recover weights or validate biological mechanisms.

## Other archived material

[Behavioral examples](behavioral_fixture_status.csv), [source and behavior checks](reported_fixtures.tex), [restricted replacements](reported_replays.tex) and [retraining comparisons](reported_retraining.tex) are provided for inspection. The score command reads the three CSVs listed above.
