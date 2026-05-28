# Income Levels Prediction

**Which demographic and socio-economic factors are most closely tied to earning more than $50,000 per year?**

<img src="images/income-prediction-hero.png" alt="Income prediction analytics project hero image" style="width:70%;" />

This project explores income prediction using U.S. Census Bureau data. The goal is to predict whether an individual's annual income exceeds $50,000 based on demographic attributes such as age, education, occupation, marital status, work hours, and capital gains.

Using a neural network model, the analysis combines predictive modeling with feature interpretation. Sensitivity analysis and SHAP are used to identify which variables drive the model's predictions and whether the patterns are intuitive from a managerial perspective.

## Step 1: Data Preprocessing

The dataset contains 25,000 training records and 7,561 testing records. Each record includes 14 demographic and socio-economic attributes. The training data includes the target variable, while the test data does not.

Missing values represented by `?` were converted to missing values for proper handling. The `education` variable was removed because it duplicated the ordinal information already captured by `education-num`. Categorical variables were transformed with one-hot encoding, and the income target was encoded as:

- `0`: income `<=50K`
- `1`: income `>50K`

To reduce the impact of extreme cases, an Isolation Forest was applied with a 5% contamination rate, reducing the training set from 25,000 to approximately 23,750 observations. Numeric variables were scaled with MinMax scaling, and missing numeric values were imputed using KNN imputation with five neighbors.

The final baseline model used 89 input features after preprocessing.

## Step 2: Neural Network Model Fitting

The first artificial neural network was built as an interpretable baseline model:

- Input layer: 89 preprocessed features
- Hidden layer: 32 sigmoid units
- Output layer: 1 sigmoid unit for binary classification
- Optimizer: RMSprop
- Loss function: binary cross-entropy
- Validation split: 80/20 train-validation partition

The final tuned neural network was selected using KerasTuner RandomSearch. The best configuration used:

- Hidden units: 224
- Dropout: 0.2
- Learning rate: 0.01
- Optional second hidden layer: not selected
- Classification threshold: approximately 0.39

The tuned model was selected because it improved validation accuracy and AUC while maintaining a reasonable balance between precision and recall.

<img src="images/ann-topology.svg" alt="Tuned neural network topology: 89 inputs, 224 ReLU hidden units, dropout 0.2, sigmoid output" style="width:80%;" />

## Step 3: Predictive Performance

The baseline ANN achieved strong performance, but the tuned ANN improved overall validation performance.

| Model | Threshold | Accuracy | Precision | Recall | F1 Score | AUC-ROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline ANN | 0.50 | 0.8564 | 0.7467 | 0.6000 | 0.6654 | 0.9125 |
| Tuned ANN | 0.50 | 0.8682 | 0.8158 | 0.5761 | 0.6753 | 0.9233 |
| Tuned ANN | 0.39 | 0.8754 | 0.7712 | 0.6770 | 0.7210 | 0.9233 |

Baseline confusion matrix:

| Actual / Predicted | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 3,390 | 230 |
| Actual 1 | 452 | 678 |

Tuned model confusion matrix at threshold 0.50:

| Actual / Predicted | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| Actual 0 | 3,473 | 147 |
| Actual 1 | 479 | 651 |

The model is more prone to false negatives than false positives. In practical terms, this means it is more likely to classify a true high-income individual as earning `<=50K` than to classify a lower-income individual as earning `>50K`. For a lending use case, this error pattern is more protective of banks because it reduces risky approvals, but it may disadvantage qualified applicants.

## Step 4: Variable Importance

To understand which variables most influenced predictions, the project used sensitivity analysis and SHAP. Sensitivity analysis varied one feature at a time while holding other inputs constant, then measured how much the model output changed. SHAP was used to examine global and local feature contributions.

The most important predictors identified in the report were:

| Rank | Attribute | Interpretation |
| ---: | --- | --- |
| 1 | Capital gain | Strongest signal for higher income probability |
| 2 | Capital loss | Financial investment activity helps separate income groups |
| 3 | Hours per week | Longer work hours are associated with higher predicted income |
| 4 | Education number | Higher education levels increase predicted income probability |
| 5 | Workclass | Employment type contributes to income differences |

SHAP analysis also highlighted the importance of marital status and relationship variables, especially categories such as `Never-married`, `Husband`, and `Not-in-family`.

<img src="images/feature-importance.png" alt="Generated feature importance visual for income prediction model" style="width:70%;" />

### Important Numeric Variables

Among numeric variables, `education-num` and `capital-gain` showed clear predictive value. Higher education levels were associated with a greater probability of income above $50,000. Capital gain was especially influential for a smaller group of individuals with strong financial investment signals.

In contrast, `demogweight` was identified as one of the least important numeric variables. Its distribution overlapped heavily across income groups, suggesting limited usefulness for separating high-income and low-income individuals.

### Important Categorical Variables

The most meaningful categorical predictors included marital status, relationship status, workclass, and occupation.

**Marital and relationship status:** Individuals in married-spouse or husband categories were more likely to be associated with income above $50,000, while never-married and own-child categories generally contributed negatively to high-income prediction.

**Occupation:** Executive, managerial, and professional specialty roles were more strongly associated with predicted income above $50,000 than service or manual-labor categories.

**Education:** Higher education levels, especially bachelor's, master's, doctorate, and professional-school categories, were associated with a larger share of income above $50,000.

## Final Test Predictions

The final model was used to generate predictions for the 7,561-row test dataset. The submitted prediction file is `Team4predictions.txt`.

Prediction distribution:

| Prediction | Meaning | Count |
| --- | --- | ---: |
| `0` | Predicted income `<=50K` | 5,917 |
| `1` | Predicted income `>50K` | 1,644 |

## Repository Contents

| File | Description |
| --- | --- |
| `RSM8413GroupAssignment2_2025.pdf` | Original assignment instructions |
| `Case_writeup2 (2).ipynb` | Jupyter Notebook with preprocessing, modeling, tuning, interpretation, and prediction export |
| `Case writeup2.pdf` | Final written report |
| `Case writeup2 contribution chart.pdf` | Team contribution statement and AI appendix |
| `Team4predictions.txt` | Final binary predictions for the hidden test set |

## Notes

The original training and test CSV files are not included in this repository. The notebook expects the census data files to be available in the relative `../Data/` directory used during development.
