# Industrial Machine Failure Detection

How well can a Random Forest detect machine failures from six operating inputs compared with three documented engineering rules? This project compares both approaches on the same 2,000 test observations from the synthetic [AI4I 2020 dataset](https://doi.org/10.24432/C5HS5C).

**The rules detected 57 of 68 failures with no false alarms. The selected Random Forest detected 49 and raised 8 false alarms.** The rules have an advantage here because they reproduce three conditions used to generate the dataset.

## Run the project

Use Python 3.12 and run these commands from the repository root. The dataset is included at `data/ai4i2020.csv`.

```bash
python -m pip install -r requirements.txt
python src/comparison.py
```

The comparison trains the selected forest once and prints metrics, confusion counts, detection overlap and results by failure mechanism.

To reproduce the model selection experiments, run the longer workflow separately.

```bash
python src/model_experiments.py
```

## Test results

Both classifiers predict the binary `Machine failure` label for the current observation. A positive prediction means the classifier flagged a failure. The dataset provides no forecast horizon.

| Metric | Rule-based | Selected Random Forest |
|---|---:|---:|
| Precision | 100.00% | 85.96% |
| Recall | 83.82% | 72.06% |
| **F1-score** | **91.20%** | **78.40%** |
| Specificity | 100.00% | 99.59% |
| Accuracy | 99.45% | 98.65% |
| True positives | 57 | 49 |
| False positives | 0 | 8 |
| False negatives | 11 | 19 |
| True negatives | 1,932 | 1,924 |

A classifier that always predicted normal operation would achieve 96.60% test accuracy while missing every failure. F1 summarizes the trade-off between catching failures and avoiding false alarms.

### Which failures did the models miss?

Both models caught 49 failures. The rules caught 8 more, and the forest caught none that the rules missed. Of the 11 failures both missed, 9 carried only the tool wear flag and 2 had no mechanism flag.

| Mechanism | Failed test rows | Rules detected | Forest detected |
|---|---:|---:|---:|
| Tool wear (TWF) | 10 | 1 | 1 |
| Heat dissipation (HDF) | 29 | 29 | 25 |
| Power (PWF) | 13 | 13 | 12 |
| Overstrain (OSF) | 16 | 16 | 13 |
| Random (RNF) | 0 | 0 | 0 |

These counts group binary predictions by the recorded flags. A row can carry several flags. The detected TWF row also triggered a deterministic rule. No failed test row carried the RNF flag, so RNF recall cannot be estimated.

## Data and preprocessing

The dataset contains 10,000 observations, including 339 failures (3.39%). A stratified 80/20 split with seed 42 assigned 271 failures to training and 68 to testing.

- Both approaches use product type, air and process temperatures (K), rotational speed (rpm), torque (Nm) and tool wear (min).
- The rules use the original product types. The forest encodes L, M and H as 0, 1 and 2. It receives no calculated power, temperature difference or wear-load features.
- The inputs exclude both identifiers and all five failure flags. The flags support rule verification and error analysis.
- No missing values or duplicate rows were found, including after removing identifiers.
- The overall label disagreed with the flags on 27 rows. Eighteen had only RNF flagged despite a negative label, and nine had a positive label with no flags. The original labels were retained.

Air and process temperatures were positively correlated (+0.88). Rotational speed and torque were negatively correlated (−0.88).

<details>
<summary>Feature correlation matrix</summary>

![Correlation matrix for the five numerical inputs](results/figures/correlation_matrix.png)

</details>

## Rule-based detection

The classifier flags a failure when any condition below holds. Each rule matched its corresponding flag on all 10,000 rows.

| Rule | Failure condition | Flagged rows |
|---|---|---:|
| Power | Torque × 2π × rpm / 60 falls below 3,500 W or exceeds 9,000 W | 95 |
| Heat dissipation | Process temperature minus air temperature is below 8.6 K and speed is below 1,380 rpm | 115 |
| Overstrain | Tool wear × torque exceeds 11,000 for L, 12,000 for M or 13,000 for H | 98 |

The dataset also contains 46 TWF flags and 19 RNF flags. Adding a wear-only rule at each integer threshold from 0 to 280 minutes failed to improve the overall classifier's training F1 of 91.8164%. The final classifier retains the three deterministic rules.

<details>
<summary>Tool wear probabilities and threshold experiment</summary>

![Observed failure rates by tool wear interval](results/figures/tool_wear_probability.png)

![Training F1 across candidate tool wear thresholds](results/figures/threshold_optimization.png)

</details>

## Random Forest development

The experiments used stratified five-fold cross-validation on the 8,000 training rows. Each score is the mean validation F1 across folds.

| Experiment | Validation F1 |
|---|---:|
| Unweighted baseline, 100 trees | 67.0554% |
| Balanced class weights, 100 trees | 70.3143% |
| Initial grid search, 36 configurations | 70.5005% |
| Extended grid search, 15 configurations | 76.4022% |
| Unrestricted forest after threshold selection | **77.8704%** |
| Regularized forest selected for comparison | **77.4553%** |

Balancing the baseline raised recall from 54.26% to 68.27% while precision fell from 88.73% to 72.80%. The extended search favored equal class weights and all six candidate features at each split.

The threshold experiment evaluated 91 cutoffs using out-of-fold probabilities from the unrestricted forest. Both forests use the same decision rule, `P(failure) > 0.52`. They share 50 trees, Gini impurity, bootstrap sampling, a minimum split size of 2 and seed 42.

### Why select the simpler forest?

The regularization search tested 16 combinations of maximum depth and minimum leaf size at the fixed cutoff.

| Measure | Unrestricted | Selected |
|---|---:|---:|
| Maximum depth setting | Unlimited | 15 |
| Minimum samples per leaf | 1 | 2 |
| Mean training F1 | 99.7220% | 92.1406% |
| Mean validation F1 | 77.8704% | 77.4553% |
| Training–validation gap | 21.8516 pp | 14.6853 pp |
| Mean fitted tree depth | 16.64 | 14.64 |
| Total fitted nodes | 10,590 | 8,942 |
| Test F1 | 78.0488% | 78.4000% |

Applying **Occam’s razor**, we accepted about 0.42 percentage points less validation F1 for 15.56% fewer nodes. The smaller gap alone does not establish better generalization. On the test split, the selected forest caught one additional failure overall and raised one additional false alarm.

The unrestricted forest's learning curve rose from 54.44% to 75.96% validation F1 as training subsets grew from 1,280 to 6,400 rows per fold. Torque ranked first in impurity-based importance for both forests (37.42% unrestricted, 38.99% selected).

## Project structure

| Path | Purpose |
|---|---|
| `src/analysis.py` | Explore the dataset, verify rules and generate figures |
| `src/preprocessing.py` | Load, split and encode observations |
| `src/rule_based.py` | Apply the rules and investigate wear thresholds |
| `src/machine_learning.py` | Build, train and predict with either forest |
| `src/model_experiments.py` | Reproduce the six development stages and compare forest complexity |
| `src/comparison.py` | Compare the rules with the selected forest |
| `src/terminal.py` | Format terminal headings and tables |
| `src/visualization.py` | Save figures to `results/figures/` |

Run `python src/analysis.py`, `python src/preprocessing.py` or `python src/rule_based.py` to inspect those stages separately.

## Limitations and next steps

The results describe a synthetic dataset. The test split had already been inspected before the final regularization investigation. Tuning used training folds, but a fresh dataset would be needed for independent confirmation.

- [x] Explore the data, export exploratory figures and verify the rules
- [x] Reproduce model selection and compare both approaches on the same test rows
- [ ] Add comparative figures and CSV exports
- [ ] Add unit tests and finalize documentation

Future work could evaluate physics-based features, Gradient Boosting and real machine observations.

## Dataset credit

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i), UCI Machine Learning Repository (2020). [DOI 10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
