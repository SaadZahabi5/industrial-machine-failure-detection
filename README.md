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

## Technologies Used

- Python 3.12
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Git and GitHub

## Project Roadmap

- [x] Problem definition
- [x] Understanding physical failure mechanisms
- [x] Exploratory data analysis
- [x] Mathematical failure rule verification
- [x] Data preprocessing
- [ ] Rule-based failure detection
- [ ] Machine learning implementation
- [ ] Performance evaluation and comparison
- [ ] Final documentation

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the exploratory data analysis:

```bash
python analysis.py
```

Run the data preprocessing:

```bash
python preprocessing.py
```

## Limitations

The dataset is synthetic and its deterministic failure generation rules are publicly documented. Therefore, the rule-based approach has prior knowledge of the underlying failure conditions.

The results of this project should not be interpreted as validation on real industrial machinery.

## Dataset Reference

AI4I 2020 Predictive Maintenance Dataset (2020). UCI Machine Learning Repository.

- Dataset: https://archive.ics.uci.edu/dataset/601/ai4i
- DOI: https://doi.org/10.24432/C5HS5C
- Dataset License: CC BY 4.0