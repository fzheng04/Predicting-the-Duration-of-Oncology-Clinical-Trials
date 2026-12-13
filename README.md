
# Predicting the Duration of Oncology Clinical Trials

A machine learning research project exploring whether oncology clinical trial duration can be predicted using information available at trial registration. In addition to comparing regression models, this project investigates how temporal selection bias can inflate predictive performance and obscure the contribution of clinical features.

**New Jersey Institute of Technology | DS675 Machine Learning | December 2026**

## Project Overview

Oncology clinical trials can take years to complete. Unexpected delays increase research costs, complicate resource planning, and postpone patient access to new treatments. Predicting trial duration before a study begins could help sponsors establish more realistic timelines and allocate resources more effectively.

This project evaluates multiple machine learning regression models on nearly 10,000 completed oncology clinical trials. Our methodology includes data preprocessing, feature engineering, hyperparameter tuning, model comparison, ablation studies, and model interpretability.

### Key Findings

- Log-transformed Random Forest achieved an MAE of **2.03 years**, approximately **25% lower than the median baseline**.
- Enhanced XGBoost achieved an R² of **0.9027**, but further investigation revealed a strong dependence on temporal selection bias.
- Removing two identified temporal proxies reduced XGBoost's R² to **0.2277**, while still outperforming the median baseline by approximately **11.2% in MAE**.
- Clinical trial phase, sponsor type, and intervention types emerged as the strongest remaining predictors after removing the identified temporal proxies.

## Dataset

The dataset was obtained from Kaggle and contains oncology clinical trial records sourced from ClinicalTrials.gov.

**Dataset:** [Global Oncology Clinical Trials (2020–2024)](https://www.kaggle.com/datasets/abdurrahmanhakanacar/global-oncology-clinical-trials-2020-2024)

| Dataset Property | Value |
|---|---:|
| Original Records | 10,000 |
| Cleaned Records | 9,991 |
| Original Columns | 14 |
| Columns After Feature Engineering | 53 |
| Training Samples | 7,992 |
| Testing Samples | 1,999 |
| Median Trial Duration | 3.54 years |
| Trials Lasting Over 20 Years | 92 |

The target variable, `trial_duration`, was calculated as:

```
trial_duration = (completion_date - start_date).days / 365.25
```

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- KaggleHub
- Joblib
- Jupyter Notebook
- Google Colab

## Methodology

### 1. Data Cleaning and Preprocessing

- Audited 10,000 clinical trial records for duplicates and missing values.
- Standardized mixed-precision dates (`YYYY-MM` and `YYYY-MM-DD`).
- Assigned month-only dates to the 15th day of the month.
- Removed nine records with zero or negative trial durations.
- Distinguished missing clinical trial phases from explicitly unspecified phases.
- Grouped infrequent lead sponsors to reduce categorical feature dimensionality.
- Excluded actual patient enrollment and completion dates from model inputs to prevent direct data leakage.

### 2. Feature Engineering

The original dataset was expanded from 14 to 53 columns through feature engineering.

Engineered features included:

- 18 multi-label cancer group indicators.
- 12 binary intervention type indicators.
- Number of conditions associated with each trial.
- Number of intervention types.
- Number of cancer groups.
- Start year and start month for temporal experiments.
- Date precision indicators.

Cancer conditions were categorized using regular expression-based keyword matching, allowing individual trials to belong to multiple cancer groups.

### 3. Model Training and Hyperparameter Tuning

A shared 80/20 train-test split was established using stratification by trial duration quintiles and a random seed of 42.

All final benchmark models and ablation experiments were evaluated on the same held-out test set.

Hyperparameter tuning was conducted using `RandomizedSearchCV` with five-fold cross-validation on the training data.

The following regression models were evaluated:

- Median Baseline
- Linear Regression (initial exploratory benchmark)
- Ridge Regression
- Lasso Regression
- Random Forest
- Histogram Gradient Boosting
- XGBoost

To address the right-skewed distribution of clinical trial durations, the main regression models were trained using both the original target and a log-transformed target.

```python
y_train_log = np.log1p(y_train)
```

Predictions were converted back to years using:

```python
predictions = np.expm1(log_predictions)
```

### 4. Evaluation Metrics

Model performance was evaluated using three metrics:

- **Mean Absolute Error (MAE):** Average absolute prediction error in years.
- **Root Mean Squared Error (RMSE):** Prediction error that places greater emphasis on large errors.
- **R² Score:** Measures the proportion of target variance explained by the model relative to a constant-mean predictor.

## Model Performance

### Main Regression Benchmark

| Model | Target | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Median Baseline | Raw | 2.7097 | 3.9992 | -0.0645 |
| Ridge Regression | Raw | 2.2126 | 3.1905 | 0.3225 |
| Lasso Regression | Raw | 2.2139 | 3.1939 | 0.3211 |
| Random Forest | Raw | 2.1333 | 3.1293 | 0.3483 |
| HistGradientBoosting | Raw | 2.1578 | **3.0947** | **0.3626** |
| Ridge Regression | Log | 2.1529 | 3.4040 | 0.2288 |
| Lasso Regression | Log | 2.1734 | 3.4184 | 0.2223 |
| **Random Forest** | **Log** | **2.0336** | 3.1841 | 0.3252 |
| HistGradientBoosting | Log | 2.0654 | 3.2231 | 0.3086 |

Log-transforming the target improved MAE across all four model families.

Random Forest trained on the log-transformed target achieved the lowest MAE in the main regression benchmark, reducing prediction error by approximately 25% compared to the median baseline.

However, these models retain the start-date precision indicator, which was subsequently identified as a potential temporal proxy.

## Related Research

Four existing Kaggle notebooks were reviewed to establish a foundation for the project's methodology.

| Author | Research Task | Approach |
|---|---|---|
| abacilla | Patient Enrollment Prediction | Regression Models and XGBoost |
| sasakitetsuya | Descriptive Analysis | Cancer Categorization and Statistical Analysis |
| Badrnezhad | Clinical Trial Clustering | K-Means Clustering |
| Acar | Exploratory Data Analysis | Statistical Visualization |

Unlike the reviewed notebooks, this project specifically addresses clinical trial duration as a supervised regression problem.

We adapted abacilla's XGBoost pipeline to predict trial duration rather than patient enrollment and extended the approach through feature engineering, ablation studies, permutation importance, and subgroup error analysis.

## XGBoost Ablation Study

A five-stage ablation study was conducted to evaluate the contributions of engineered features and investigate the model's dependence on temporal information.

All experiments used identical training and testing records and the same tuned XGBoost hyperparameters.

### Selected Hyperparameters

```python
{
    "n_estimators": 500,
    "max_depth": 3,
    "learning_rate": 0.05,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "random_state": 42
}
```

### Experimental Results

| Experiment | Features | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Median Baseline | 0 | 2.7097 | 3.9992 | -0.0645 |
| A - Adapted XGBoost | 7 | 0.9998 | 1.2200 | 0.9009 |
| B - A Without Start Year | 6 | 2.4562 | 3.4416 | 0.2117 |
| C - Enhanced XGBoost | 41 | **0.9876** | **1.2089** | **0.9027** |
| D - C Without Start Year | 40 | 2.2111 | 3.1676 | 0.3322 |
| E - D Without Date Precision | 39 | 2.4073 | 3.4065 | 0.2277 |

Feature counts represent input columns before one-hot encoding.

### Experimental Findings

- Experiment C achieved the highest observed predictive performance.
- Engineered features reduced MAE by approximately 10% when comparing Experiments B and D, both of which exclude start year.
- Removing start year caused R² to decrease from 0.9027 to 0.3322.
- Removing the additional date precision proxy further reduced R² to 0.2277.
- Experiment E still improved MAE by approximately 11.2% compared to the naive median baseline.

## Temporal Selection Bias

One of the most significant findings of this project was the identification of temporal selection bias.

The dataset exclusively contains clinical trials completed between 2020 and 2024. As a result, the year a trial began is strongly associated with its possible duration.

For example, a trial beginning in 2023 could not have lasted five years and still appeared in a dataset restricted to trials completed by 2024.

Consequently, the model could achieve seemingly excellent predictive performance by exploiting the dataset's completion window rather than learning meaningful relationships between clinical characteristics and trial duration.

### Date Precision as a Hidden Temporal Proxy

Further investigation revealed that `start_month_only`, an indicator representing whether a start date was recorded with month-only precision, also contained indirect historical information.

| Trial Start Decade | Month-Only Start Dates |
|---|---:|
| 2000s | 35.10% |
| 2010s | 15.36% |
| 2020s | 0.00% |

Within the training set:

| Date Precision | Average Start Year | Average Duration |
|---|---:|---:|
| Full Date | 2018.15 | 4.09 years |
| Month Only | 2012.90 | 8.39 years |

Trials with month-only start dates began approximately 5.25 years earlier on average and lasted more than twice as long.

This demonstrated that removing an obvious temporal feature does not necessarily eliminate a model's access to historical information.

Experiment E removes both `start_year` and `start_month_only`, although it retains the calendar month of trial start.

Removing these two features reduces the model's reliance on identified temporal proxies but does not eliminate the underlying selection bias in the dataset.

## Model Interpretability

Permutation feature importance was calculated using ten repetitions per feature, measuring the increase in MAE after randomly shuffling each feature.

Before removing temporal proxies, start year dominated the model's predictions. Shuffling this feature increased MAE by approximately 2.69 years.

After removing the two identified temporal proxies, more meaningful clinical and organizational predictors emerged.

### Experiment E Feature Importance

| Feature | Increase in MAE (Years) |
|---|---:|
| Clinical Trial Phase | 0.3647 |
| Sponsor Type | 0.2160 |
| Intervention Types | 0.0491 |
| Radiation Intervention | 0.0372 |
| Study Type | 0.0368 |
| Diagnostic Test Intervention | 0.0273 |

These results suggest that clinical trial phase, sponsor type, and intervention characteristics provide useful predictive information.

Feature importance represents the model's reliance on individual predictors and should not be interpreted as evidence of causation.

## Subgroup Error Analysis

Prediction errors were evaluated across clinical trial phases and cancer groups to identify differences in model performance.

### Clinical Trial Phase

| Phase | Test Samples | MAE (Years) |
|---|---:|---:|
| Not Specified | 525 | 3.1737 |
| Phase 2/3 | 12 | 2.9910 |
| Phase 3 | 110 | 2.6593 |
| Phase 2 | 337 | 2.2385 |
| Phase 1 | 284 | 2.2085 |
| Early Phase 1 | 25 | 2.0469 |
| Missing | 573 | 2.0024 |
| Phase 1/2 | 112 | 1.8384 |
| Phase 4 | 21 | 1.4976 |

### Selected Cancer Groups

| Cancer Group | Test Samples | MAE (Years) |
|---|---:|---:|
| Sarcoma | 50 | 3.6940 |
| Pancreatic | 64 | 3.0594 |
| Leukemia/MDS | 135 | 2.7270 |
| Lymphoma | 116 | 2.6115 |
| Prostate | 132 | 2.6059 |
| Breast | 312 | 2.4416 |
| Lung | 179 | 2.2125 |
| Supportive Care | 103 | 2.0571 |
| Kidney/Bladder | 88 | 1.9663 |

The analysis revealed substantial differences in prediction accuracy across clinical trial categories.

These findings are descriptive rather than statistically significant comparisons. Some clinical trial phases contain relatively small test samples, and individual trials can belong to multiple cancer groups.

## Repository Structure

```
Predicting-the-Duration-of-Oncology-Clinical-Trials/
│
├── DS675_Milestone4_Report_Oncology_Trial_Duration
├── DS675_Oncology_Trials_Presentation-v2.pptx
├── Milestone 4 - Predicting Oncology Trial Duration.docx
└── README.md
```

| File | Description |
|---|---|
| [Jupyter Notebook](./DS675_Milestone4_Report_Oncology_Trial_Duration) | Complete implementation, preprocessing, model training, ablation studies, and visualizations. |
| [Final Research Report](./Milestone%204%20-%20Predicting%20Oncology%20Trial%20Duration.docx) | Detailed documentation of the methodology, results, limitations, and findings. |
| [Project Presentation](./DS675_Oncology_Trials_Presentation-v2.pptx) | Final presentation summarizing the research and individual contributions. |

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/fzheng04/Predicting-the-Duration-of-Oncology-Clinical-Trials.git

cd Predicting-the-Duration-of-Oncology-Clinical-Trials
```

### 2. Install Dependencies

```bash
pip install pandas numpy scikit-learn xgboost matplotlib kagglehub joblib jupyter
```

### 3. Open the Notebook

The notebook is currently stored without an `.ipynb` extension. Copy it with the standard Jupyter Notebook extension before opening it.

```bash
cp DS675_Milestone4_Report_Oncology_Trial_Duration oncology_trial_duration.ipynb

jupyter notebook oncology_trial_duration.ipynb
```

Alternatively, upload the renamed notebook to Google Colab.

The dataset is downloaded automatically through KaggleHub:

```python
import kagglehub

path = kagglehub.dataset_download(
    "abdurrahmanhakanacar/global-oncology-clinical-trials-2020-2024"
)
```

Run the notebook cells sequentially to reproduce the analysis.

The notebook generates the following artifacts during execution:

- `clean_trials_v2.csv`
- `best_model_v2.joblib`

The saved best-model pipeline predicts on the log scale and requires `np.expm1()` to convert predictions back to years.

Generated artifacts are not currently committed to the repository. Dependencies are not version-pinned, so reproduced results may vary slightly.

The performance tables in this README use the notebook's saved results. The written report contains slightly different Random Forest metrics.

## Limitations

- The dataset contains only trials completed between 2020 and 2024, introducing temporal selection bias.
- Ongoing and terminated trials are excluded.
- Month-only dates required midpoint imputation, introducing uncertainty into calculated durations.
- Keyword-based cancer categorization may misclassify some clinical conditions.
- Evaluation was conducted on a single frozen train-test split.
- Registration-time availability of all historical metadata cannot be independently verified.
- Differences in feature sets and preprocessing prevent direct attribution of performance differences solely to model architecture.

This project is an academic research study and has not been validated for production or clinical forecasting.

## Future Work

- Incorporate survival analysis to account for right-censored clinical trials.
- Evaluate Cox Proportional Hazards and Random Survival Forest models.
- Include ongoing clinical trials in the dataset.
- Perform independent temporal validation on newer clinical trial cohorts.
- Incorporate planned enrollment, number of clinical sites, and biomarker eligibility criteria.
- Compare Random Forest and XGBoost using identical feature sets without the identified temporal proxies.
- Improve cancer categorization using standardized clinical terminology.

## Conclusion

This project demonstrates that machine learning models can extract useful predictive information from oncology clinical trial metadata.

While Enhanced XGBoost achieved an R² exceeding 0.90, systematic ablation studies revealed that much of this performance was attributable to the dataset's restricted completion window and associated temporal proxies.

After removing these features, clinical trial phase, sponsor type, and intervention characteristics remained useful predictors.

The findings highlight the importance of rigorous feature selection, model interpretability, and bias investigation when developing machine learning models for real-world healthcare applications.

## Contributors

### Nathalie Villa

- Dataset auditing and exploratory data analysis.
- Data cleaning and preprocessing.
- Cancer and intervention feature engineering.
- Stratified train-test split design.

### Hiren Gajipara

- Initial regression modeling pipeline.
- Categorical encoding and preprocessing.
- Cross-validation and hyperparameter tuning.
- Raw versus log-transformed target comparison.
- Model evaluation and artifact serialization.

### [Fei Zheng](https://github.com/fzheng04)

- Review and consolidation of four existing Kaggle notebooks.
- Reimplementation and enhancement of the XGBoost pipeline.
- Design and implementation of a five-stage ablation study.
- Identification and investigation of temporal selection bias.
- Permutation feature importance analysis.
- Subgroup prediction error analysis across clinical trial phases and cancer groups.

---

Developed as a group research project for **DS675 Machine Learning** at the **New Jersey Institute of Technology (NJIT)**.
