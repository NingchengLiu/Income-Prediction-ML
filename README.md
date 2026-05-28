# Income Prediction with Machine Learning

This repository contains a group assignment project for predicting whether an individual's annual income exceeds $50,000 using U.S. Census demographic and socio-economic data.

## Project Overview

The goal is to build and evaluate neural network models for binary income classification:

- `0`: income is less than or equal to $50,000
- `1`: income is greater than $50,000

The analysis uses census attributes such as age, workclass, education level, marital status, occupation, relationship, capital gain, capital loss, weekly work hours, and native country.

## Repository Contents

| File | Description |
| --- | --- |
| `RSM8413GroupAssignment2_2025.pdf` | Original assignment instructions |
| `Case_writeup2 (2).ipynb` | Jupyter Notebook containing preprocessing, neural network modeling, tuning, SHAP analysis, and prediction export |
| `Case writeup2.pdf` | Final project report |
| `Case writeup2 contribution chart.pdf` | Team contribution statement and AI appendix |
| `Team4predictions.txt` | Final test-set predictions, one binary prediction per line |

## Methodology

The project workflow includes:

1. Loading the U.S. Census training and test datasets.
2. Handling missing values represented by `?`.
3. Dropping duplicated education information where appropriate.
4. One-hot encoding categorical variables.
5. Scaling numeric variables with MinMax scaling.
6. Removing outliers with Isolation Forest.
7. Training a baseline artificial neural network.
8. Using KerasTuner RandomSearch to tune the final neural network.
9. Evaluating validation accuracy, precision, recall, F1 score, AUC, and confusion matrix.
10. Interpreting feature importance with sensitivity analysis and SHAP.
11. Exporting final binary predictions for the hidden test set.

## Results

### Baseline Neural Network

The baseline artificial neural network used 89 one-hot encoded input features, one hidden layer with 32 sigmoid units, and one sigmoid output unit. It was trained with RMSprop and binary cross-entropy.

Validation results for the baseline model:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.8564 |
| Precision | 0.7467 |
| Recall | 0.6000 |
| F1 score | 0.6654 |
| AUC-ROC | 0.9125 |

Baseline confusion matrix:

| Actual / Predicted | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 3,390 | 230 |
| Actual 1 | 452 | 678 |

The baseline model made more false negative errors than false positive errors, meaning it was more likely to classify a true high-income individual as low-income than the reverse.

### Tuned Neural Network

The final tuned neural network selected by KerasTuner RandomSearch used:

- 224 hidden units
- 0.2 dropout
- Learning rate of 0.01
- Optimized classification threshold of approximately 0.39

Validation performance:

| Metric | Threshold 0.50 | Threshold 0.39 |
| --- | ---: | ---: |
| Accuracy | 0.8682 | 0.8754 |
| Precision | 0.8158 | 0.7712 |
| Recall | 0.5761 | 0.6770 |
| F1 score | 0.6753 | 0.7210 |
| AUC-ROC | 0.9233 | 0.9233 |

Confusion matrix at threshold 0.50:

| Actual / Predicted | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 3,473 | 147 |
| Actual 1 | 479 | 651 |

The optimized threshold improved validation accuracy from 86.82% to 87.54% and improved recall and F1 score for the high-income class.

### Feature Importance

Important predictors discussed in the report include:

- Capital gain
- Education level
- Marital status
- Relationship status
- Workclass

Demographic weight was identified as one of the least important variables.

The SHAP and sensitivity analysis results support the finding that financial variables, education, and family or relationship status are the strongest predictors of income above $50,000.

## Prediction File

`Team4predictions.txt` contains 7,561 predictions for the assignment test dataset.

Each line contains one value:

- `0` for predicted income `<=50K`
- `1` for predicted income `>50K`

Prediction distribution:

| Prediction | Count |
| --- | ---: |
| `0` | 5,917 |
| `1` | 1,644 |

## Notes

The original training and test CSV datasets are not included in this repository. The notebook expects the data files to be available in the relative path used during development.
