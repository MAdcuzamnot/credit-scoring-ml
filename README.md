# Credit Scoring — Loan Default Prediction

An end-to-end machine learning project focused on predicting loan defaults using borrower financial information and credit history.

The project covers exploratory data analysis, data preprocessing, model training, threshold optimization, feature importance analysis, and model evaluation.

## Dataset

**Source:** [Credit Risk Dataset — Hugging Face](https://huggingface.co/datasets/RPD123-byte/credit-risk-datasets)

| Property | Value |
|---|---|
| Observations | 150,000 |
| Original features | 19 |
| Target variable | `default` |
| Non-default (0) | 79.82% |
| Default (1) | 20.18% |

The target variable represents whether a borrower defaulted on a loan:

- `0` — Non-default
- `1` — Default

The dataset is excluded from the repository.

## Project Structure

```text
credit-scoring-ml/
├── notebooks/
│   ├── 01_EDA.ipynb
│   └── 02_Preprocessing.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## 1. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset and identify potential relationships between borrower characteristics and loan defaults.

The analysis included:

- Missing value analysis
- Target distribution and class imbalance
- Loan amount distribution
- Annual income distribution
- Debt-to-income ratio analysis
- Outlier detection using the IQR method
- Default rates across borrower groups
- Feature correlation analysis
- Categorical feature exploration

### Key EDA Findings

**Class imbalance**

Approximately 20.18% of borrowers defaulted, while 79.82% did not.

This imbalance makes accuracy alone insufficient for evaluating classification performance.

**Loan amount**

Higher loan amounts were associated with higher observed default rates.

**Annual income**

Borrowers with lower annual income generally demonstrated higher observed default rates.

**Debt-to-income ratio**

Higher DTI values were generally associated with increased default risk in the observed data.

**Feature correlations**

Interest rate, credit grade, and sub-grade showed strong correlations with one another.

These relationships require careful interpretation because correlated features may contain overlapping predictive information.

## 2. Data Preprocessing

A Scikit-learn preprocessing pipeline was implemented to prepare the dataset for machine learning.

### Data Splitting

The dataset was divided using stratified sampling:

| Dataset | Observations | Percentage |
|---|---:|---:|
| Training | 96,000 | 64% |
| Validation | 24,000 | 16% |
| Testing | 30,000 | 20% |

Stratification was used to preserve the original target class distribution.

### Missing Value Imputation

Missing values were handled using `SimpleImputer`.

Numerical features were imputed using the median.

Preprocessing statistics were learned exclusively from the training data to prevent data leakage.

### Categorical Encoding

Categorical features were transformed using `OneHotEncoder`.

The following features were encoded:

- `grade`
- `sub_grade`
- `home_ownership`
- `verification_status`
- `purpose`

### Feature Scaling

Numerical features were standardized using `StandardScaler`.

Standardization transforms features to approximately zero mean and unit variance on the training dataset.

### Pipeline

`ColumnTransformer` and `Pipeline` were used to combine preprocessing and model training into a reproducible workflow.

## 3. Machine Learning Models

Three classification algorithms were trained and compared.

### Logistic Regression

Logistic Regression was used as the initial baseline model.

It provides a relatively simple and interpretable approach to binary classification.

### Random Forest

Random Forest was used to model nonlinear relationships and interactions between borrower characteristics.

The baseline configuration included:

- `n_estimators=100`
- `max_depth=12`
- `random_state=42`

### CatBoost

CatBoost was used as a gradient boosting model for tabular data.

The configuration included:

- `iterations=300`
- `depth=6`
- `learning_rate=0.05`
- `loss_function="Logloss"`
- `random_seed=42`

All three models were evaluated using the same validation dataset.

## 4. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

Because of class imbalance, particular attention was paid to recall, precision, and F1-score.

### Classification Threshold Optimization

Classification thresholds from 0.10 to 0.50 were evaluated using the validation dataset.

The threshold achieving the highest F1-score among the evaluated candidates was selected for each model.

A threshold of **0.20** achieved the highest validation F1-score for all three models.

Lowering the threshold increased recall but also increased false positives.

## 5. Model Comparison

The following results were obtained on the validation dataset:

| Model | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.6991 | 0.3072 | 0.6718 | 0.4216 |
| Random Forest | 0.6993 | 0.3006 | 0.6879 | 0.4184 |
| **CatBoost** | **0.7061** | **0.3112** | 0.6699 | **0.4250** |

All classification metrics in this table were calculated using the selected threshold of 0.20.

**CatBoost achieved the highest validation ROC-AUC and F1-score among the evaluated models.**

However, differences between models were relatively small.

## 6. Class Weight Experiment

An additional experiment was performed using Logistic Regression with:

```python
class_weight="balanced"
```

This setting assigns higher weights to the minority class during training.

### Results

Both models were compared at the default classification threshold of 0.50.

| Metric | Original Logistic Regression | Balanced Logistic Regression |
|---|---:|---:|
| Precision | 0.5550 | 0.3089 |
| Recall | 0.0500 | 0.6670 |
| F1-score | 0.0917 | 0.4222 |
| ROC-AUC | 0.6991 | 0.6994 |

Class weighting substantially increased recall while reducing precision.

ROC-AUC remained nearly unchanged.

This experiment demonstrated that class weighting can change classification behavior without substantially improving the model's ranking ability.

## 7. Feature Importance

Feature importance was analyzed using CatBoost's built-in importance method.

The most influential features included:

1. `int_rate` — Interest rate
2. `grade` — Credit grade
3. `term` — Loan term
4. `annual_inc` — Annual income
5. `dti` — Debt-to-income ratio

Interest rate was the most influential individual feature according to CatBoost's importance measure.

Feature importance describes model behavior and does not establish causal relationships.

Highly correlated features may share predictive information.

## 8. Final Model

CatBoost was selected based on validation ROC-AUC and F1-score.

The final CatBoost pipeline was retrained on the combined training and validation dataset containing 120,000 observations.

The classification threshold was fixed at **0.20**.

### Final Test Results

| Metric | Score |
|---|---:|
| **ROC-AUC** | **0.7126** |
| Precision | 0.3170 |
| **Recall** | **0.6753** |
| **F1-score** | **0.4314** |
| Accuracy | 0.6407 |

### Confusion Matrix

| Actual / Predicted | Non-default (0) | Default (1) |
|---|---:|---:|
| Non-default (0) | 15,133 | 8,812 |
| Default (1) | 1,966 | 4,089 |

The final model correctly identified **4,089 out of 6,055 defaults**, achieving a recall of approximately **67.53%**.

However, it also generated **8,812 false positives**.

The results demonstrate the trade-off between detecting potential defaults and incorrectly classifying reliable borrowers as high risk.

## 9. Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- CatBoost
- Jupyter Notebook

## 10. Installation

Clone the repository:

```bash
git clone https://github.com/MAdcuzamnot/credit-scoring-ml.git
cd credit-scoring-ml
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset from the source linked above and place the prepared CSV file at:

```text
Dataset/lending_club_clean.csv
```

Open the notebooks:

```bash
jupyter notebook
```

Recommended execution order:

1. `notebooks/01_EDA.ipynb`
2. `notebooks/02_Preprocessing.ipynb`

## 11. Limitations

This project was developed as an educational machine learning experiment.

Several limitations should be considered:

- **Class imbalance:** Approximately 20% of observations belong to the default class.
- **Threshold selection:** The classification threshold was selected using validation F1-score rather than expected financial costs.
- **Feature availability:** The availability of `int_rate`, `grade`, and `sub_grade` at prediction time requires verification.
- **Feature correlation:** Strong correlations between some features may complicate feature importance interpretation.
- **Evaluation methodology:** The test dataset was accessed during earlier baseline experiments. Therefore, the final test metrics should not be considered a fully independent estimate of generalization performance.
- **Model validation:** The reported results come from a single data split rather than repeated cross-validation.

The model is not intended for real-world credit approval decisions without additional validation.

## 12. Future Improvements

Potential improvements include:

- Cross-validation
- Hyperparameter tuning
- Probability calibration
- SHAP-based model interpretation
- Cost-sensitive threshold optimization
- More detailed feature leakage analysis
- Additional experiments using CatBoost's native categorical feature handling

## Conclusion

This project demonstrates an end-to-end machine learning workflow for credit default prediction.

Three classification algorithms were compared, and CatBoost achieved the highest validation ROC-AUC and F1-score.

The final CatBoost model achieved a test ROC-AUC of **0.7126** and recall of **67.53%** at a classification threshold of 0.20.

The project highlights the importance of preprocessing pipelines, class imbalance handling, appropriate evaluation metrics, and classification threshold selection in credit risk modeling.