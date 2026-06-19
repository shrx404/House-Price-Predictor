# Housing Price Prediction Project

## Project Overview

This project provides a comprehensive end-to-end machine learning pipeline to predict house prices using the **Housing Prices Dataset**. We explore the data, perform feature engineering, and evaluate multiple regression models to identify the most accurate predictor of property value.

## Project Structure

- **Data Loading:** Conditional download using `kagglehub`.
- **Exploratory Data Analysis (EDA):** Visualizing distributions and categorical counts.
- **Data Cleaning:** Handling duplicates and one-hot encoding categorical variables.
- **Model Building:** Implementing Linear Regression, Random Forest, and Gradient Boosting.
- **Optimization:** Feature scaling, log transformations, and hyperparameter tuning (GridSearch).
- **Evaluation:** Using MAE, RMSE, and $R^2$ scores.

---

## Data Visualization & Insights

### 1. Price Distribution

We observed a right-skewed distribution in housing prices, which led us to apply log transformations in advanced modeling stages to normalize the target variable.

![Price Distribution](charts/price_distribution.png)

### 2. Feature Correlations

Key drivers for price include **Area**, **Bathrooms**, and **Air Conditioning**. The heatmap below illustrates how different features relate to the final sale price.

![Correlation Heatmap](charts/correlation_heatmap.png)

### 3. Model Predictions

We compared actual vs. predicted values for our primary models. While Linear Regression provided a strong baseline, ensemble methods were tested to capture non-linear relationships.

|              Linear Regression              |            Random Forest            |
| :-----------------------------------------: | :---------------------------------: |
| ![LinReg](charts/actual_vs_pred_linreg.png) | ![RF](charts/actual_vs_pred_rf.png) |

---

## Model Performance Summary

After testing various configurations, we compared the R2 scores of all models to determine the best fit for this specific dataset:

![Model Comparison](charts/model_comparison.png)

### Key Findings:

- **Linear Regression:** Achieved a top R2 of approximately 0.65, showing that price correlates linearly with most features.
- **Gradient Boosting:** Reached comparable performance (~0.648) and proved robust against outliers after log-transformation.
- **Feature Engineering:** Creating a 'Luxury Score' and 'Area per Bedroom' ratio provided significant boosts to model interpretability.

---

## How to Run

1. **Setup & Dependencies:** Install the required packages (`pandas`, `seaborn`, `scikit-learn`, and `kagglehub`) using one of the following options:
   - **Using `uv` (Recommended):** Get started immediately by syncing all required packages:
     ```bash
     uv sync
     ```
   - **Using `pip`:** Install the packages manually:
     ```bash
     pip install pandas seaborn scikit-learn kagglehub
     ```
2. **Dataset:** The script automatically downloads `Housing.csv` if not present.
3. **Execution:** Run the notebook cells sequentially to reproduce the preprocessing and model results.

## Tools Used

- **Python** (Pandas, NumPy)
- **Matplotlib & Seaborn** (Visualization)
- **Scikit-Learn** (Modeling & Preprocessing)
