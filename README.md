# Telecom Customer Churn Prediction

[Click here to go to the web app](https://telecom-customer-churn-prediction-mjzb.onrender.com)

## 1. Introduction

Customer churn is the rate at which customers stop doing business with a company is one of the most expensive problems a subscription based business can face. Acquiring a new customer typically costs far more than retaining an existing one, which means even a small improvement in churn prediction can translate into meaningful revenue savings.

This project aims to build an end-to-end machine learning system that predicts whether a telecom customer is likely to churn, based on their account information, subscribed services, contract type, and billing details. The scope of the project covers the full pipeline: exploratory data analysis (EDA), data preprocessing, model experimentation, model selection, and finally deployment of the trained model behind a simple web interface using Flask so that a non technical user can input a customer's details and instantly get a churn prediction.

The end goal is a lightweight, production ready demo that takes raw customer data all the way to an actionable business prediction.

## 2. Background

### Dataset

The project uses the **Telco Customer Churn** [dataset](WA_Fn-UseC_-Telco-Customer-Churn.csv), a public dataset that simulates a telecom company's customer base. It contains **7,043 customer records** and **21 columns**, including:

- **Demographics**: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account information**: `tenure` (months with the company), `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
- **Subscribed services**: `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Target variable**: `Churn` (Yes/No — whether the customer left the company)

📁 The dataset is available at: [Dataset](./data/WA_Fn-UseC_-Telco-Customer-Churn.csv)

## Tools Used

| Tool / Library | What it does (in simple terms) |
|---|---|
| **Pandas** | Loads and manipulates the tabular data (like Excel, but in code) used for cleaning, grouping, and transforming the dataset. |
| **NumPy** | Handles numerical operations efficiently, used here mainly to convert Yes/No labels into 1/0. |
| **Matplotlib & Seaborn** | Used to visualize the data (charts, distributions) during EDA to spot patterns visually. |
| **Scikit-learn** | The core machine learning library used for splitting data, building models (Decision Tree, Random Forest), and evaluating performance. |
| **imbalanced-learn (SMOTEENN)** | A technique to fix "imbalanced data" (explained in detail in Section 4) so the model doesn't ignore the minority class. |
| **Pickle** | Saves the trained model to disk as a file, so it can be reloaded later without retraining, this is what powers the web app. |
| **Flask** | A lightweight Python web framework used to build the backend server that receives user input and returns a churn prediction. |

## 3. Exploratory Data Analysis (EDA)

The EDA and preprocessing pipeline was performed step by step in the notebook: [`churn_EDA.ipynb`](./churn_EDA.ipynb)

Here is what was done, and why:

**Step 1: Load and inspect the data**
The raw CSV was loaded and inspected using `.info()` to understand column types, null counts, and overall structure. This immediately revealed that `TotalCharges` was stored as an `object` (text) type instead of a number — a red flag, since it's meant to be numeric.

```python
telco_base_data = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
telco_base_data.info(verbose = True)
```
*Insight: Confirms dataset shape (7,043 rows × 21 columns) and flags `TotalCharges` as a data type issue to fix.*

**Step 2: Fix data types and handle missing values**
`TotalCharges` was force-converted to numeric using `errors='coerce'`, which turns any non-numeric entry (blank strings, in this case) into `NaN`. These nulls were then identified and dropped, since they represented a very small fraction of the data (customers with zero tenure and no charges yet).

```python
telco_data.TotalCharges = pd.to_numeric(telco_data.TotalCharges, errors='coerce')
telco_data.isnull().sum()
telco_data.loc[telco_data['TotalCharges'].isnull() == True]
telco_data.dropna(how='any', inplace=True)
```
*Insight: Ensures `TotalCharges` is usable in numeric calculations/modeling and removes incomplete records that would otherwise break downstream steps.*

**Step 3: Bucket `tenure` into groups**
Rather than treating `tenure` (months as a customer) as a raw number, it was binned into 12-month groups (e.g., "1-12", "13-24", ..., "61-72"). This turns a continuous variable into a categorical one that's easier for tree-based models to split on and easier for humans to interpret ("new customers" vs. "long-term customers").

```python
labels = ["{0} - {1}".format(i, i + 11) for i in range(1, 72, 12)]
telco_data['tenure_group'] = pd.cut(telco_data.tenure, range(1, 80, 12), right=False, labels=labels)
telco_data['tenure_group'].value_counts()
```
*Insight: Reveals how customers are distributed across tenure brackets — useful for spotting whether churn is concentrated among newer customers.*

**Step 4: Drop irrelevant columns and encode the target**
`customerID` (a unique identifier with no predictive value) and the raw `tenure` column (now replaced by `tenure_group`) were dropped. The target column `Churn` was converted from `Yes`/`No` text to `1`/`0` so it could be used numerically by ML models.

```python
telco_data.drop(columns=['customerID', 'tenure'], axis=1, inplace=True)
telco_data['Churn'] = np.where(telco_data.Churn == 'Yes', 1, 0)
```
*Insight: Cleans the feature set down to only meaningful predictors and makes the target model-ready.*

**Step 5: One-hot encode categorical features**
All remaining categorical columns (`gender`, `Contract`, `InternetService`, etc.) were converted into one-hot encoded (dummy) columns using `pd.get_dummies()`, since ML models require numeric input. The final processed dataset was then saved as `telecom_customer_churn.csv` for use in the modeling stage.

```python
telco_data_dummies = pd.get_dummies(telco_data)
telco_data_dummies.to_csv('telecom_customer_churn.csv')
```
*Insight: Produces a fully numeric feature matrix, ready to be fed directly into scikit-learn models.*

## 4. Model Building

The full modeling workflow is documented in the notebook: [`model_building.ipynb`](./model_building.ipynb)

**Step-by-step process:**

1. **Load the preprocessed data** from `telecom_customer_churn.csv` and drop the stray `Unnamed: 0` index column left over from the CSV export.
2. **Split into features (X) and target (y)**, where `y` is the `Churn` column and `X` is everything else.
3. **Train/test split** using an 80/20 split (`test_size=0.2`).
4. **Baseline model Decision Tree**: A `DecisionTreeClassifier` (gini criterion, `max_depth=6`, `min_samples_leaf=8`) was trained on the raw split data. This gave a solid but imperfect accuracy of **78.46%**, with noticeably weaker recall (0.54) on the churn class (class `1`) a sign that the model was biased toward predicting "no churn," which is the majority class.

5. **Address class imbalance with SMOTEENN**: Since churners (`Churn = 1`) are a minority in the dataset, the model naturally learns to favor the majority class. SMOTEENN was applied to fix this (explained below).
6. **Retrain after resampling**: The same Decision Tree architecture was retrained on the SMOTEENN resampled data, and separately, a `RandomForestClassifier` was also trained both with and without SMOTEENN, to compare performance.
7. **Save the final model** using `pickle`, so it can be loaded directly by the Flask web app without retraining.

```python
sm = SMOTEENN(random_state=42)
X_resampled, y_resampled = sm.fit_resample(x, y)

xr_train, xr_test, yr_train, yr_test = train_test_split(X_resampled, y_resampled, test_size=0.2)

model_dt_smote = DecisionTreeClassifier(criterion="gini", random_state=100, max_depth=6, min_samples_leaf=8)
model_dt_smote.fit(xr_train, yr_train)
```

### What is SMOTE (and SMOTEENN), and why does it matter?

In this dataset, far more customers **don't** churn than **do** churn. If trained naively, a model can rack up high accuracy just by predicting "no churn" for almost everyone, while completely failing at the one thing that actually matters for the business: catching the customers who *are* about to leave.

**SMOTE** (Synthetic Minority Oversampling Technique) fixes this by generating new, synthetic examples of the minority class (churners) based on the characteristics of existing minority samples, rather than simply duplicating them. **SMOTEENN** goes a step further by combining SMOTE's oversampling with **Edited Nearest Neighbors (ENN)**, a cleaning step that removes ambiguous or noisy samples near the class boundary. The result is a more balanced *and* cleaner training set, which helps the model learn genuine churn patterns instead of majority class shortcuts.

### Model Comparison

| Model | Accuracy | Recall (Churn class) |
|---|---|---|
| Decision Tree (baseline) | 78.46% | 0.54 |
| Decision Tree + SMOTEENN | 94.58% | 0.96 |
| Random Forest (baseline) | 80.09% | 0.45 |
| **Random Forest + SMOTEENN** | **94.66%** | **0.97** |

### **Best performing and finalized model:**
The **Random Forest Classifier trained on SMOTEENN resampled data** delivered the best overall balance of accuracy (94.66%) and recall on the churn class (0.97), meaning it was the most reliable at correctly identifying customers who were actually going to churn, the metric that matters most for a real world retention use case. This model was serialized using `pickle` (`customer_churn_prediction_model.sav`) and used to power the Flask web application.

## 5. Web App

The trained model is served through a small **Flask** backend (`app.py`) paired with a simple HTML frontend. The core challenge in deployment is that the model expects data in the exact same *shape* it was trained on (one-hot encoded columns, `tenure_group` instead of raw `tenure`, etc.), while the frontend simply sends raw, human-readable input (e.g., `tenure = 5`, `Contract = "Month-to-month"`).

The backend bridges this gap in the `/predict` route:

1. The incoming JSON payload from the frontend is converted into a single-row Pandas DataFrame.
2. The raw `tenure` value is manually mapped into the same `tenure_group` buckets used during training (since the model has no concept of raw `tenure`).
3. The now-redundant `tenure` column is dropped.
4. The DataFrame is one-hot encoded with `pd.get_dummies()`, mirroring the EDA step.
5. Because a single form submission won't naturally generate *all* the one-hot columns the model was trained on, the DataFrame is **reindexed** against the saved list of training columns (`model_columns.pkl`), filling any missing columns with `0`. This guarantees the input always matches the model's expected feature layout, regardless of which categorical option the user picked.
6. The processed row is passed to `model.predict()`, and the binary prediction is translated into a human readable message before being returned as JSON.

```python
data = request.get_json()
df = pd.DataFrame([data])

tenure = df.loc[0, "tenure"]

if tenure <= 12:
    group = "1 - 12"
elif tenure <= 24:
    group = "13 - 24"
elif tenure <= 36:
    group = "25 - 36"
elif tenure <= 48:
    group = "37 - 48"
elif tenure <= 60:
    group = "49 - 60"
else:
    group = "61 - 72"

df["tenure_group"] = group

# Remove tenure
df.drop("tenure", axis=1, inplace=True)

# One-hot encoding
df = pd.get_dummies(df)

# Match training columns
df = df.reindex(columns=model_columns, fill_value=0)

prediction = model.predict(df)[0]
result = "Customer is likely to Churn" if prediction == 1 else "Customer is not likely to Churn"
```

## 6. Conclusion

- Class imbalance was the single biggest factor limiting model performance, addressing it with SMOTEENN improved accuracy from ~80% to ~95% and, more importantly, boosted recall on the churn class from under 0.55 to 0.97.
- Tree based ensemble methods (Random Forest) slightly but consistently outperformed a single Decision Tree, both with and without resampling, confirming the value of ensembling for this tabular classification task.
- Feature engineering choices, particularly bucketing `tenure` into groups and one-hot encoding categorical service/contract features made the dataset far more model friendly than using raw fields directly.
- A model is only as useful as its deployment: reindexing incoming inference data against the exact training-time column schema was essential to prevent silent feature mismatches in production.
- The final Random Forest + SMOTEENN model, wrapped in a Flask API, demonstrates a complete and reproducible path from raw customer data to a real-time, actionable churn prediction.

## 7. Closing Thoughts

**Telecom Customer Churn Prediction | Personal Project**

- Engineered an end to end churn prediction pipeline in Python, performing data cleaning, feature engineering (tenure bucketing, one-hot encoding), and exploratory analysis on a 7,000+ record telecom customer dataset to identify key churn indicators.
- Trained and benchmarked multiple classification models (Decision Tree, Random Forest), applying SMOTEENN to resolve class imbalance and improve churn-class recall from 54% to 97%, resulting in a final Random Forest model with 94.66% test accuracy.
- Deployed the trained model on render as a real time prediction service using Flask, designing a preprocessing layer to transform raw user input into the model's expected feature schema, enabling instant churn predictions through a web interface.