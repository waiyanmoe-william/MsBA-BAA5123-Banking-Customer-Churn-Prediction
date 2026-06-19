# Banking Customer Churn Prediction

A binary classification project that predicts whether a bank customer will leave (churn) based on demographic, account, and behavioural features. Built as part of the AI and Decision-Making module in the Master of Business Analytics (MsBA) programme at Sunway University.

The dataset contains 10,000 customer records with a 20.37% churn rate. Eight machine learning models were trained and evaluated across three class-balancing strategies. A Gradient Boosting Machine achieved the best test-set performance at 86.96% accuracy and 0.868 ROC-AUC. An interactive Streamlit web application accompanies the analysis, allowing bank staff to run individual churn predictions in real time.

---

## Team

**Group 7**

- Fatin Nurfarzana Binti Abd Razak
- Nadee Tharanga Hapuarachchige Dona
- Wai Yan Moe
- Yew Yen Bin

---

## Business Objectives

1. **Understanding Churn Drivers** — Study the dataset to identify key factors that contribute to customer churn, examining financial details, customer characteristics, and banking activities to understand why customers are leaving.

2. **Predictive Model Development** — Construct and assess a range of models to accurately predict customer churn, choosing the best performer based on essential performance metrics to support sound decision-making.

3. **Practical Implementation** — Create a user-friendly web application that enables bank staff to use the predictive model for immediate detection of customers likely to churn, thereby enabling effective retention actions and enhancing customer satisfaction.

---

## Dataset

The data comes from a publicly available Kaggle dataset (`Churn_Modelling.csv`) with the following characteristics:

| Property | Value |
|----------|-------|
| Records | 10,000 |
| Features (original) | 13 |
| Features (after engineering) | 13 |
| Target variable | `Exited` (1 = churned, 0 = retained) |
| Class split | 79.63% retained, 20.37% churned |
| Geography | France, Germany, Spain |

Feature engineering steps included one-hot encoding Geography, dropping identifiers (RowNumber, CustomerId, Surname), and creating tenure groupings. Variance Inflation Factor analysis was used to remove multicollinear features.

---

## Methodology

### Exploratory Data Analysis

The EDA phase examined feature distributions, correlations, and churn patterns across customer segments. Age emerged as the strongest differentiator, with customers over 50 churning at notably higher rates. Germany showed a disproportionately high churn rate (32.4%) relative to France and Spain, despite a smaller customer base. Single-product customers were roughly 2.5 times more likely to churn than those with multiple products.

Eight visualisations were produced to surface these patterns:

| # | Visualisation | Key Insight |
|---|---------------|-------------|
| 1 | Correlation Heatmap | Identifies multicollinearity and feature relationships |
| 2 | Churn Rate by Category | Geography, gender, and tenure group churn splits |
| 3 | Stacked Histograms | Multi-categorical churn proportions across segments |
| 4 | Geographic Bubble Map | Country-level churn rate and customer concentration |
| 5 | Pair Plot | Pairwise feature distributions coloured by churn status |
| 6 | Feature Correlation Bar | Direction and strength of each feature's relationship with churn |
| 7 | Box Plots | Distribution spread of key features for churned vs retained |
| 8 | Distribution Comparison | Overlaid density plots with median annotations |

### Class Balancing

The imbalanced target variable (80/20 split) was addressed with three strategies:

1. **No Balancing** — baseline, no resampling
2. **SMOTE** — Synthetic Minority Over-sampling Technique
3. **SMOTE + Random Undersampling** — combined approach to balance both classes

### Model Training

Eight classifiers were evaluated using 10-fold stratified cross-validation:

| Model | Abbreviation |
|-------|-------------|
| Logistic Regression (L2) | LR_L2 |
| K-Nearest Neighbours (k=7) | KNN7 |
| Classification and Regression Tree | CART |
| Naive Bayes | NB |
| Support Vector Machine (Linear) | SVM_Linear |
| Gradient Boosting Machine | GBM |
| Random Forest (Gini, 100 trees) | RF_Gini100 |
| Multi-Layer Perceptron | MLP |

The top four models by cross-validation accuracy were promoted to test-set evaluation with a full suite of metrics.

### Feature Selection

Four selection methods were applied — Pearson correlation, Chi-squared test, GBM feature importance, and Random Forest feature importance. Features selected by three or more methods were retained. Age, NumOfProducts, Balance, and EstimatedSalary were selected by all four methods.

---

## Results

### Cross-Validation (Best per Model)

| Model | Best Method | Mean Accuracy | Std |
|-------|------------|---------------|-----|
| RF_Gini100 | SMOTE + RU | 91.59% | 0.0123 |
| GBM | No Balancing | 85.91% | 0.0117 |
| MLP | SMOTE + RU | 85.70% | 0.0102 |
| CART | SMOTE + RU | 84.49% | 0.0090 |

### Test-Set Performance (Top 4 Models)

| Model | Accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|-------|----------|-----------|-------------|-------------|-----|---------|
| GBM | 0.8696 | 0.7767 | 0.4829 | 0.9656 | 0.5955 | 0.8685 |
| RF_Gini100 | 0.8400 | 0.5992 | 0.5895 | 0.9021 | 0.5943 | 0.8529 |
| MLP | 0.7924 | 0.4835 | 0.6479 | 0.8283 | 0.5537 | 0.8235 |
| CART | 0.7856 | 0.4676 | 0.5654 | 0.8402 | 0.5118 | 0.7028 |

### Final Model

A Voting Classifier combining GBM and Random Forest (soft voting) was selected as the final ensemble, achieving 87.2% accuracy, 87.0% ROC-AUC, and 96.6% specificity — effectively minimising false positives whilst balancing precision at 78.3%.

### Key Findings

- Age is the strongest predictor of churn (38.3% GBM importance). Customers under 30 and over 50 churn at higher rates than those in the 30-50 bracket.
- Single-product customers are 2.5x more likely to churn than multi-product users. Cross-selling reduces churn risk significantly.
- Germany has the highest churn rate (32.4%) compared to France (16.2%) and Spain (16.7%), despite having fewer customers.
- Inactive members churn at roughly double the rate of active members.

---

## Limitations and Future Work

While the model provides strong predictive performance, several limitations should be acknowledged:

**Data Constraints** — The model's performance is inherently dependant on the quality and completeness of the data. Critical behavioural features such as granular transaction histories and digital engagement metrics were unavailable, which could have limited its ability to capture nuanced customer behaviour. Future enhancements could integrate multi-source datasets such as CRM systems or web analytics to enrich feature engineering. Techniques such as federated learning could also enable privacy-preserving incorporation of sensitive data.

**Class Imbalance** — The dataset displayed an imbalance between churners and non-churners, which may bias the model toward the majority class and reduce recall for the underrepresented churn class. Future work could focus on adjusting decision thresholds or exploring advanced sampling techniques such as ADASYN or cost-sensitive learning algorithms.

---

## Project Structure

```
bank-churn-prediction/
├── README.md
├── .gitignore
├── app.py                        # Streamlit web application
├── notebooks/
│   ├── eda.ipynb                 # Exploratory data analysis
│   └── models.ipynb              # Model training and evaluation
├── src/
│   ├── eda.py                    # Python export of EDA notebook
│   └── models.py                 # Python export of models notebook
├── data/
│   ├── churn_modelling.csv       # Raw dataset
│   ├── feature_engineered.csv    # Post-feature-engineering dataset
│   └── cleaned_with_target.csv   # Cleaned dataset with target variable
├── model_results/
│   ├── cv_accuracy_results.csv   # Cross-validation scores (8 models x 3 methods)
│   ├── test_set_metrics.csv      # Test-set metrics (top 4 models)
│   └── feature_analysis.csv      # Feature importances and selection results
├── output/                       # Generated artefacts
└── screenshots/                  # Application and EDA captures
```

---

## Web Application

The Streamlit app provides seven pages:

1. **Overview** — dataset summary and key statistics
2. **Data Exploration** — interactive filtering and visualisation of customer segments
3. **Feature Analysis** — feature importance rankings and selection method comparison
4. **Model Results** — cross-validation and test-set performance tables
5. **Model Code** — code snippets used during training
6. **Predictions** — individual customer churn prediction with probability scores
7. **About** — project background and team information

To run locally:

```bash
pip install streamlit pandas numpy plotly
streamlit run app.py
```

---

## Screenshots

### Web Application

| Page | Screenshot |
|------|-----------|
| Overview | ![Overview](screenshots/webapp-overview.png) |
| Predictions | ![Predictions](screenshots/webapp-prediction.png) |

### Exploratory Data Analysis

| Visualisation | Screenshot |
|---------------|-----------|
| Correlation Heatmap | ![Heatmap](screenshots/eda-correlation-heatmap.png) |
| Churn Rate by Category | ![Churn Rate](screenshots/eda-churn-rate.png) |
| Geographic Bubble Map | ![Geo Map](screenshots/eda-geographic-map.png) |
| Feature Correlation | ![Feature Correlation](screenshots/eda-feature-correlation.png) |
| Box Plots | ![Box Plots](screenshots/eda-box-plots.png) |
| Distribution Comparison | ![Distribution](screenshots/eda-distribution-comparison.png) |

---

## Tools and Libraries

| Category | Tools |
|----------|-------|
| Language | Python 3.x |
| Data handling | pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Machine learning | scikit-learn |
| Class balancing | imbalanced-learn (SMOTE) |
| Web application | Streamlit |
| Notebooks | Jupyter |
