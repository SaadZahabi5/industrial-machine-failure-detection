# Industrial Machine Failure Detection

A comparative study of rule-based mathematical methods and machine learning for industrial machine failure detection using the AI4I 2020 Predictive Maintenance Dataset.

**Project Status:** In Development

## Project Objective

The objective of this project is to compare two approaches to industrial machine failure detection:

- **Rule-Based Approach:** Detecting machine failures using predefined mathematical equations and engineering thresholds.
- **Machine Learning Approach:** Learning failure patterns from operating data using a Random Forest classifier.

Both approaches will be evaluated using the same test observations and performance metrics.

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset from the UCI Machine Learning Repository.

- Total observations: 10,000
- Input features: 6
- Normal operations: 9,661 (96.61%)
- Machine failures: 339 (3.39%)
- Data origin: Synthetic industrial data

### Input Features

| Feature | Unit |
|---|---|
| Product type | L / M / H |
| Air temperature | K |
| Process temperature | K |
| Rotational speed | RPM |
| Torque | Nm |
| Tool wear | min |

### Failure Mechanisms

| Failure type | Abbreviation | Occurrences |
|---|---|---:|
| Tool Wear Failure | TWF | 46 |
| Heat Dissipation Failure | HDF | 115 |
| Power Failure | PWF | 95 |
| Overstrain Failure | OSF | 98 |
| Random Failure | RNF | 19 |

Multiple failure mechanisms can occur within the same observation.

## Exploratory Data Analysis

The following analyses have been completed:

- Dataset inspection and data quality verification
- Missing value and duplicate detection
- Descriptive statistics
- Class imbalance analysis
- Failure mechanism distribution
- Failure label consistency analysis
- Feature distribution visualization
- Correlation analysis
- Scatter plot visualization
- Mathematical failure rule verification

### Key Findings

- No missing values or duplicate observations were detected.
- The dataset exhibits significant class imbalance.
- Air temperature and process temperature have a strong positive correlation of +0.88.
- Rotational speed and torque have a strong negative correlation of -0.88.
- 27 inconsistencies were identified between individual failure flags and the overall machine failure label.
- The original dataset labels were preserved to avoid introducing unsupported assumptions.

### Feature Correlation Matrix

![Feature Correlation Matrix](results/figures/correlation_matrix.png)

### Mathematical Rule Verification

| Failure mechanism | Predicted | Actual | Mismatches |
|---|---:|---:|---:|
| Power Failure | 95 | 95 | 0 |
| Heat Dissipation Failure | 115 | 115 | 0 |
| Overstrain Failure | 98 | 98 | 0 |

All three deterministic failure rules achieved 100% agreement with their corresponding individual failure flags.

## Data Preprocessing

- Selected six input features and one binary target.
- Excluded identifiers and individual failure flags to prevent data leakage.
- Implemented an 80/20 stratified train-test split.
- Applied ordinal encoding to product types (L=0, M=1, H=2).
- Preserved original measurements and class distributions.
- Implemented a reusable preprocessing function for both approaches.

## Rule-Based Failure Detection

The deterministic classifier implements three mathematical failure rules:

- Power Failure (PWF)
- Heat Dissipation Failure (HDF)
- Overstrain Failure (OSF)

Individual failure predictions are combined using a logical OR operation to generate binary machine failure predictions.

### Tool Wear Threshold Investigation

An additional approximate Tool Wear Failure (TWF) rule was investigated using statistical analysis and threshold optimization.

- Analyzed conditional failure probabilities using training observations.
- Evaluated 281 candidate thresholds between 0 and 280 minutes.
- Used the overall classifier F1-score as the optimization criterion.
- Baseline training F1-score: 91.8164%.
- Best training F1-score after optimization: 91.8164%.
- F1-score improvement: 0.00 percentage points.

No candidate threshold improved the baseline classifier.
Therefore, the original three-rule classifier was retained.

The approximate TWF implementation is preserved for experimental reproducibility.

#### Observed Failure Probabilities

![Tool Wear Failure Probability](results/figures/tool_wear_probability.png)

#### Threshold Optimization

![Tool Wear Threshold Optimization](results/figures/threshold_optimization.png)

## Machine Learning Baseline

An initial unweighted Random Forest classifier was implemented
using 100 decision trees and stratified 5-fold cross-validation.

### Baseline Performance

| Metric | Result |
|---|---:|
| Mean validation accuracy | 98.2125% |
| Mean validation precision | 88.7293% |
| Mean validation recall | 54.2559% |
| Mean validation F1-score | 67.0554% |
| Mean training F1-score | 100.0000% |
| F1 standard deviation | 4.7938 percentage points |

### Key Findings

- High validation accuracy masks relatively low failure detection recall.
- The training-validation F1-score gap of 32.9446 percentage points indicates substantial overfitting.
- These findings motivated subsequent class weighting and hyperparameter optimization experiments.
- Cross-validation was performed exclusively on the training dataset.

### Class Weight Investigation

Balanced class weighting was investigated while preserving
the original Random Forest hyperparameters and cross-validation
partitions.

| Metric | Unweighted | Balanced |
|---|---:|---:|
| Validation accuracy | 98.2125% | 98.0500% |
| Validation precision | 88.7293% | 72.7971% |
| Validation recall | 54.2559% | 68.2694% |
| Validation F1-score | 67.0554% | 70.3143% |
| Training F1-score | 100.0000% | 99.2688% |
| F1 standard deviation | 4.7938 pp | 2.1596 pp |

Balanced class weighting improved the mean validation F1-score
by 3.2589 percentage points and recall by 14.0135 percentage
points, at the expense of precision.

### Model Optimization

Hyperparameter optimization was performed using Grid Search
with stratified 5-fold cross-validation and mean validation
F1-score as the optimization objective.

The initial search evaluated 36 configurations. An extended
search subsequently evaluated 15 additional configurations,
investigating candidate feature counts and custom class weights.

#### Selected Hyperparameters

| Hyperparameter | Selected value |
|---|---|
| Number of trees | 50 |
| Splitting criterion | Gini |
| Maximum depth | None |
| Minimum samples per split | 2 |
| Minimum samples per leaf | 1 |
| Maximum features | All six features |
| Bootstrap sampling | Enabled |
| Class weight | None |
| Decision threshold | 0.52 |
| Random state | 42 |

#### Optimization Results

| Optimization stage | Mean validation F1-score |
|---|---:|
| Unweighted baseline | 67.0554% |
| Balanced baseline | 70.3143% |
| Initial Grid Search | 70.5005% |
| Extended Grid Search | 76.4022% |
| Decision threshold optimization | 77.8704% |

The decision threshold was optimized using 91 candidate
thresholds and out-of-fold probability predictions.

#### Key Findings

- The overall validation F1-score improved by 10.8150 percentage points.
- Allowing all six candidate features and using unweighted classification produced the best tested Random Forest configuration.
- Decision threshold optimization provided an additional improvement of 1.4682 percentage points.
- A substantial training-validation performance gap remains.
- All optimization experiments were conducted exclusively on the training dataset.
- Final model performance will be evaluated on the reserved test dataset.

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Git and GitHub

## Project Structure

```text
industrial-machine-failure-detection/
├── data/
│   └── ai4i2020.csv
├── src/
│   ├── analysis.py
│   ├── preprocessing.py
│   ├── rule_based.py
│   ├── machine_learning.py
│   ├── comparison.py
│   └── visualization.py
├── results/
│   └── figures/
│       ├── air_vs_process_temperature.png
│       ├── correlation_matrix.png
│       ├── feature_distributions.png
│       ├── rotational_speed_vs_torque.png
│       ├── threshold_optimization.png
│       └── tool_wear_probability.png
├── .gitignore
├── README.md
└── requirements.txt
```

| File | Description |
|---|---|
| `analysis.py` | Exploratory data analysis and mathematical rule verification |
| `preprocessing.py` | Dataset loading, feature selection, encoding and stratified splitting |
| `rule_based.py` | Mathematical failure detection and threshold optimization |
| `machine_learning.py` | Random Forest classification and stratified cross-validation |
| `comparison.py` | Reusable classification performance evaluation functions |
| `visualization.py` | Reusable figure-saving utilities and automated result exports |

## Project Roadmap

## Project Roadmap

- [x] Problem definition
- [x] Understanding physical failure mechanisms
- [x] Exploratory data analysis
- [x] Mathematical failure rule verification
- [x] Data preprocessing
- [x] Rule-based failure detection
- [x] Reusable performance evaluation functions
- [x] Project structure organization
- [x] Automated figure generation and export
- [x] Reusable visualization utilities
- [x] Unweighted Random Forest baseline
- [x] Stratified cross-validation
- [x] Baseline performance and overfitting analysis
- [x] Class weight investigation
- [x] Hyperparameter optimization
- [x] Decision threshold optimization
- [ ] Comparative performance evaluation
- [ ] Feature importance analysis
- [ ] Comparative results visualization and metrics export
- [ ] Unit testing
- [ ] Final documentation

## Installation and Usage

Run the following commands from the repository root.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the exploratory data analysis:

```bash
python src/analysis.py
```

Run the data preprocessing:

```bash
python src/preprocessing.py
```

Run the rule-based classifier and threshold optimization:

```bash
python src/rule_based.py
```

Evaluate the rule-based classifier:

```bash
python src/comparison.py
```

Run the Random Forest baseline, cross-validation and model optimization:

```bash
python src/machine_learning.py
```

## Limitations

The dataset is synthetic and its deterministic failure generation rules are publicly documented. Therefore, the rule-based approach has prior knowledge of the underlying failure conditions.

The results of this project should not be interpreted as validation on real industrial machinery.

## Dataset Reference

AI4I 2020 Predictive Maintenance Dataset (2020). UCI Machine Learning Repository.

- Dataset: https://archive.ics.uci.edu/dataset/601/ai4i
- DOI: https://doi.org/10.24432/C5HS5C
- Dataset License: CC BY 4.0