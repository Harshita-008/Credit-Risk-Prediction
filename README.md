# Automated Loan Eligibility and Default Prediction Using Machine Learning
## Problem Statement

Accurate loan evaluation and credit risk prediction are crucial for financial institutions. Manual assessments are often slow, subjective, and inconsistent, leading to unfair rejections or risky approvals.  

With the growth of digital banking and microfinance, traditional screening methods are impractical. Mistakes can result in financial losses for banks and missed opportunities for deserving applicants.  

Machine Learning (ML) provides a scalable, objective, and data-driven solution for automating credit assessment, identifying high-risk applicants, and improving inclusivity.  

However, ML introduces challenges such as imbalanced data, bias, and lack of interpretability, making data preprocessing and transparency key priorities.

---

## Data Collection

**Dataset:** [Credit Risk Analysis Dataset](https://www.kaggle.com/datasets/nanditapore/credit-risk-analysis)

Contains applicant demographics, financial history, employment details, and repayment records.  
Key columns include:
- `ID` – Unique applicant identifier  
- `Age`, `Income`, `Home`, `Emp_Length`, `Intent`, `Amount`, `Rate`, `Status`, `Percent_Income`, `Default`, `Cred_Length`

The dataset showed class imbalance (fewer defaults) and missing values.  
Univariate histograms were plotted to visualize distributions and detect outliers.

---

## Data Preparation

Steps performed:
- Imputed missing values (median for numericals)
- Standardized continuous features (for Logistic Regression)
- One-hot encoded categorical variables
- 80:20 train-test split

**Challenges:**
- Handling missing `Emp_Length` and `Rate`
- Managing class imbalance via class weighting
- Converting categorical to numeric
- Dropping non-informative columns

---

## Solution Methodology

### Data Cleaning & Preprocessing
- Median imputation for missing values  
- One-hot encoding for `Home` and `Intent`  
- Dropped irrelevant columns like `ID`, `Status`  
- StandardScaler used only for Logistic Regression  

### Exploratory Data Analysis (EDA)
- Visualized data distributions via histograms  
- Assessed class imbalance and feature spread  

### Data Splitting
- 80:20 stratified split to maintain class ratio consistency  

### Model Selection
Implemented and compared three ML algorithms:
1. Logistic Regression – Baseline model  
2. Decision Tree – Non-linear, interpretable model  
3. Random Forest – Ensemble model for better generalization  

- Used GridSearchCV and RandomizedSearchCV for hyperparameter tuning  
- 5-fold cross-validation during training  
- Evaluated on hold-out test set  

---

## Model Building & Algorithms

| Model | Description |
|-------|--------------|
| Logistic Regression | Linear, interpretable baseline with scaling and class weighting |
| Decision Tree | Captures non-linear patterns and rules |
| Random Forest | Ensemble of decision trees for robust, generalizable predictions |

**Implementation Notes:**
- One-hot encoding applied  
- 5-fold CV used for tuning Decision Tree and Random Forest  
- Evaluation done on hold-out test set  

---

## Model Performance & Analysis

| Model | Recall | Precision | F1-Score | ROC-AUC |
|--------|---------|------------|------------|------------|
| Logistic Regression | 33.05% | 17.33% | 22.74% | 47.39% |
| Decision Tree (Tuned) | 91.71% | 49.97% | 64.69% | 89.33% |
| Random Forest (Tuned) | 88.78% | 50.96% | 64.75% | 89.60% |

**Key Observations:**
- Random Forest achieved the best overall performance  
- Class weighting improved recall for the minority (default) class  
- Random Forest showed stable cross-validation performance  

---

## Interpretability & Feature Insights

**Feature Importance (Tree-based Models):**
- Top predictors: `Income`, `Amount`, `Credit History`, `Percent_Income`

**Logistic Regression Coefficients:**
- Provided linear interpretability on how variables affect default risk.

**Insights:**
- Helps financial institutions focus on key applicant traits and make transparent, fair lending decisions.

---

## Assessment of Solution

**Strengths:**
- Effective preprocessing and class imbalance handling  
- Comprehensive metric-based evaluation  
- Random Forest achieved high predictive reliability  

**Limitations:**
- No advanced feature engineering (e.g., debt-to-income ratio)  
- No SHAP/LIME interpretability  
- Validation limited to a single test split  

**Impact:**
- Strong foundation for automated, data-driven credit risk systems  
- Potential for improved scalability and fairness

---

## Recommendations & Next Steps

**Recommendations:**
- Add new features (e.g., DTI ratio, employment stability)
- Use SHAP/LIME for deeper interpretability  
- Perform external validation on different datasets  
- Try oversampling (SMOTE) along with class weighting  
- Build an interactive dashboard or API for deployment  

**Next Steps:**
- Continuously retrain models on new data  
- Regularly review predictions for fairness and compliance  

---
