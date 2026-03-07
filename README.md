# Credit Default Prediction Project

## 1. Project Overview
The goal of this project is to build a machine learning model to predict whether a bank client will default on a credit loan (Binary Classification).
The project involves a complete ML pipeline implementation, ranging from Exploratory Data Analysis (EDA) to model deployment, including the development of custom algorithms from scratch (Decision Tree, Random Forest, Gradient Boosting).

**Target Metric:**
*   **F1-Score:** Must exceed 0.5 for the minority class (1 - Default).
*   **Gini:** Secondary metric ($2 \times AUC - 1$).

**Datasets:**
*   `course_project_train.csv` (7,500 samples) - Training data.
*   `course_project_test.csv` (2,500 samples) - Test data (inference).

## 2. Exploratory Data Analysis (EDA)
A deep analysis of the data revealed several critical issues that guided the preprocessing strategy.

### 2.1. Class Imbalance
The target variable `Credit Default` is imbalanced:
*   **Class 0 (No Default):** ~72%
*   **Class 1 (Default):** ~28%

![Class Balance](class_balance.png)
*Figure 1: Target variable distribution.*

**Decision:** Use `stratify` for train/validation splits and apply `class_weight='balanced'` (or `auto_class_weights` in CatBoost) during modeling.

### 2.2. Feature Distributions & Normality Check
I used Q-Q plots to check for normality.
*   **Observation:** Features like `Annual Income` and `Current Loan Amount` showed heavy right tails (non-normal distribution).
*   **Action:** Applied Log-transformation (`np.log1p`) to `Annual Income` to normalize the distribution for linear models.

### 2.3. Missing Values & Outliers
*   **Missing Values:** `Months since last delinquent` had >50% missing values. This implies the client never had a delinquency. I created a new binary feature `Never_delinquent` instead of simple imputation.
*   **Outliers:** Found `Credit Score > 850` (likely x10 error) and `Current Loan Amount = 99999999` (dummy value). These were corrected during preprocessing.

## 3. Preprocessing & Feature Engineering
Based on the EDA, a robust pipeline was constructed.

### 3.1. Feature Engineering (FE)
*   **`Credit_Utilization`**: Ratio of `Current Credit Balance` to `Maximum Open Credit`.
*   **`Debt_to_Income`**: Ratio of `Monthly Debt` to monthly income.
*   **`Log_Annual_Income`**: Log-transformed income.

### 3.2. Multicollinearity Removal
Based on the Spearman correlation matrix analysis, features with correlation > 0.75 were dropped to improve model stability:
*   **Dropped:** `Annual Income` (kept `Log_Annual_Income`).
*   **Dropped:** `Current Credit Balance` (redundant with utilization).
*   **Dropped:** `Bankruptcies` (highly correlated with Public Records).

![Correlation Matrix](correlation_matrix.png)
*Figure 2: Correlation matrix after feature selection.*

## 4. Methodology & Custom Algorithms
The workflow uses `sklearn.pipeline.Pipeline` and `ColumnTransformer` to prevent data leakage.

### 4.1. "Hard Mode" Implementation
To understand the inner workings of ensemble methods, I implemented the following algorithms from **scratch** using Python & NumPy:
1.  **`CustomDecisionTree`**: Recursive binary splitting using Gini Impurity.
2.  **`CustomRandomForest`**: Ensemble of custom trees using Bootstrap sampling.
3.  **`CustomGradientBoosting`**: Sequential training of regression trees on the pseudo-residuals (negative gradient) of the Log-Loss function.

### 4.2. Models "Out of the Box"
For comparison, I used industry-standard libraries:
*   **Logistic Regression** (Baseline).
*   **Random Forest / Gradient Boosting** (Scikit-Learn).
*   **CatBoost** (Advanced Gradient Boosting).

## 5. Results & Evaluation

### Threshold Tuning
Due to class imbalance, the default threshold of 0.5 is rarely optimal for F1-score. I performed threshold tuning for the best model (CatBoost).
*   **Optimal Threshold found:** ~0.33
*   This significantly boosted the Recall for the minority class.

![Threshold Tuning](threshold_tuning.png)
*Figure 3: F1-Score vs Threshold for CatBoost model.*

### Final Leaderboard

| Model | Implementation | Threshold | F1-Score | Gini |
| :--- | :--- | :--- | :--- | :--- |
| **CatBoost** | Library (Tuned) | 0.33 | **0.5099** | 0.3983 |
| **Logistic Regression** | Sklearn | 0.50 (Balanced) | **0.5078** | 0.4103 |
| Gradient Boosting | Sklearn | 0.30 | 0.4984 | 0.4109 |
| Random Forest | Sklearn | 0.50 | 0.4851 | 0.3985 |
| Random Forest | **Custom** | 0.30 | 0.4814 | 0.4069 |
| Gradient Boosting | **Custom** | 0.30 | 0.4692 | 0.3844 |
| Decision Tree | Sklearn | 0.50 | 0.4591 | 0.3516 |
| Decision Tree | **Custom** | 0.30 | 0.3923 | 0.3231 |

### Key Conclusions
1.  **Target Achieved:** The F1-score > 0.5 requirement was met by both CatBoost and Logistic Regression.
2.  **Linear Model Performance:** Logistic Regression performed surprisingly well (2nd place). This validates the effectiveness of the preprocessing steps (handling outliers and removing multicollinearity).
3.  **Custom vs. Library:** The custom implementations of Random Forest and Boosting achieved results very close to Scikit-Learn. The slight gap is due to the lack of advanced optimizations (like pruning or histogram-based splitting) present in production libraries.
4.  **Winner:** **CatBoost** was chosen for the final inference due to its robustness with tabular data and the ability to fine-tune the classification threshold.

## 6. Inference
The final predictions on the `test` dataset were generated using the CatBoost model with the optimized threshold.
*   **Output file:** `nekonn_predictions_final.csv`