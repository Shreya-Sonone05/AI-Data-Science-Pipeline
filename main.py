import pandas as pd
import os
from dotenv import load_dotenv
from google import genai
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)
from sklearn.model_selection import cross_val_score
# ==============================
# 1. LOAD ENVIRONMENT
# ==============================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)


# ==============================
# 2. LOAD DATASET
# ==============================

df = pd.read_csv(
    "data/The Titanic dataset.csv",
    header=1
)

print("========== DATASET LOADED ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())


# ==============================
# 3. DATA CLEANING
# ==============================

print("\n========== BEFORE CLEANING ==========")
print("Shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

# Store duplicate count BEFORE cleaning
duplicates_before = df.duplicated().sum()


# Rename column
df.rename(columns={"Unnamed: 3": "name"}, inplace=True)

# Replace invalid missing-value markers
df["age"] = df["age"].replace("?", pd.NA)
df["fare"] = df["fare"].replace("**", pd.NA)

# Convert numeric columns
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["fare"] = pd.to_numeric(df["fare"], errors="coerce")

# Fill numerical missing values
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())
df["family"] = df["family"].fillna(df["family"].median())

# Fill categorical missing values
df["gender"] = df["gender"].fillna(df["gender"].mode()[0])
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# Remove duplicates
df.drop_duplicates(inplace=True)
# Reset index after removing rows
df.reset_index(drop=True, inplace=True)

print("\n========== AFTER CLEANING ==========")
print("Shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)
# ==============================
# 4. FEATURE ENGINEERING
# ==============================

# Extract passenger title correctly
def extract_title(name):
    if "," in name:
        # Example: "Abbott, Mr. Rossmore Edward"
        return name.split(",")[1].strip().split(".")[0]
    else:
        # Example: "Mr. Anthony" or "Master. Eugene Joseph"
        return name.split(".")[0].strip()

df["title"] = df["name"].apply(extract_title)

# Create family size feature
df["family"] = df["family"].astype(int)
df["family_size"] = df["family"] + 1

# Create age groups
df["age_group"] = pd.cut(
    df["age"],
    bins=[0, 12, 18, 35, 60, 100],
    labels=["Child", "Teenager", "Young Adult", "Adult", "Senior"]
)

print("\n========== FEATURE ENGINEERING ==========")

print("\nTitle distribution:")
print(df["title"].value_counts(dropna=False))

print("\nFamily size distribution:")
print(df["family_size"].value_counts().sort_index())

print("\nAge group distribution:")
print(df["age_group"].value_counts())
# ==============================
# 5. REMOVE UNNECESSARY COLUMNS
# ==============================
# Remove redundant/non-predictive columns
df.drop(columns=["sn", "family","date","name"], inplace=True)
print("\n========== FINAL DATASET FOR ML ==========")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nData types:")
print(df.dtypes)

# ==============================
# 6. EXPLORATORY DATA ANALYSIS
# ==============================

import matplotlib.pyplot as plt
import seaborn as sns

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Survival distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="survived")
plt.title("Survival Distribution")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.show()


# 2. Survival by gender
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="gender", hue="survived")
plt.title("Survival by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of Passengers")
plt.show()


# 3. Survival by passenger class
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="pclass", hue="survived")
plt.title("Survival by Passenger Class")
plt.xlabel("Passenger Class")
plt.ylabel("Number of Passengers")
plt.show()


# 4. Age distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="age", bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Passengers")
plt.show()


# 5. Fare distribution
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="fare", bins=30, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Number of Passengers")
plt.show()


# 6. Survival by age group
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="age_group", hue="survived")
plt.title("Survival by Age Group")
plt.xlabel("Age Group")
plt.ylabel("Number of Passengers")
plt.xticks(rotation=30)
plt.show()


# 7. Correlation heatmap
numeric_columns = [
    "pclass",
    "survived",
    "age",
    "fare",
    "family_size"
]

plt.figure(figsize=(8, 6))
sns.heatmap(
    df[numeric_columns].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.show()

# ==============================
# 7. ML PREPROCESSING
# ==============================

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

print("\n========== ML PREPROCESSING ==========")

# Separate features and target
X = df.drop(columns=["survived"])
y = df["survived"]

print("Features:")
print(X.columns.tolist())

print("\nTarget:")
print("survived")

# Identify categorical and numerical columns
categorical_columns = [
    "gender",
    "embarked",
    "title",
    "age_group"
]

numerical_columns = [
    "pclass",
    "age",
    "fare",
    "family_size"
]

print("\nCategorical columns:")
print(categorical_columns)

print("\nNumerical columns:")
print(numerical_columns)

# Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)
# ==============================
# 8. MODEL TRAINING
# ==============================

from sklearn.linear_model import LogisticRegression

print("\n========== MODEL TRAINING ==========")

# Create Logistic Regression model
model = LogisticRegression(max_iter=1000)

# Train the model
model.fit(X_train_processed, y_train)

print("Logistic Regression model trained successfully.")
# ==============================
# 9. MODEL PREDICTION
# ==============================

y_pred = model.predict(X_test_processed)

print("\n========== PREDICTIONS ==========")
print("First 10 predictions:")
print(y_pred[:10])

print("\nFirst 10 actual values:")
print(y_test.iloc[:10].values)
# ==============================
# 10. MODEL EVALUATION
# ==============================

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ==============================
# 11. CONFUSION MATRIX VISUALIZATION
# ==============================

from sklearn.metrics import ConfusionMatrixDisplay

plt.figure(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred
)

plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# ==============================
# 12. RANDOM FOREST MODEL
# ==============================

from sklearn.ensemble import RandomForestClassifier

print("\n========== RANDOM FOREST ==========")

random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(X_train_processed, y_train)

print("Random Forest model trained successfully.")


# Predictions
rf_predictions = random_forest.predict(X_test_processed)

print("\nFirst 10 Random Forest predictions:")
print(rf_predictions[:10])

print("\nFirst 10 actual values:")
print(y_test.values[:10])


# Evaluation
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\n========== RANDOM FOREST EVALUATION ==========")
print("Accuracy:", rf_accuracy)

print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))

# ==============================
# CROSS VALIDATION
# ==============================

print("\n========== CROSS VALIDATION ==========")

# Logistic Regression Cross Validation
lr_cv_scores = cross_val_score(
    model,
    X_train_processed,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nLogistic Regression CV Scores:")
print(lr_cv_scores)

print("Logistic Regression Mean CV Accuracy:",
      lr_cv_scores.mean())


# Random Forest Cross Validation
rf_cv_scores = cross_val_score(
    random_forest,
    X_train_processed,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nRandom Forest CV Scores:")
print(rf_cv_scores)

print("Random Forest Mean CV Accuracy:",
      rf_cv_scores.mean())
# ==============================
# RANDOM FOREST HYPERPARAMETER TUNING
# ==============================

from sklearn.model_selection import GridSearchCV

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2]
}

grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("\n========== RANDOM FOREST HYPERPARAMETER TUNING ==========")

grid_search.fit(X_train_processed, y_train)

print("Best Parameters:")
print(grid_search.best_params_)

print("Best CV Accuracy:")
print(grid_search.best_score_)

# Get best model
best_rf = grid_search.best_estimator_

# Predictions
best_rf_predictions = best_rf.predict(X_test_processed)

best_rf_accuracy = accuracy_score(
    y_test,
    best_rf_predictions
)

print("\nBest Random Forest Test Accuracy:")
print(best_rf_accuracy)


# ==============================
# TUNED RANDOM FOREST EVALUATION
# ==============================

print("\n========== TUNED RANDOM FOREST EVALUATION ==========")

print("Test Accuracy:",
      best_rf_accuracy)

print("\nClassification Report:")
print(classification_report(
    y_test,
    best_rf_predictions
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    best_rf_predictions
))

# ==============================
# TUNED RANDOM FOREST ROC-AUC
# ==============================

best_rf_probabilities = best_rf.predict_proba(
    X_test_processed
)[:, 1]

best_rf_auc = roc_auc_score(
    y_test,
    best_rf_probabilities
)

print("\nTuned Random Forest ROC-AUC:",
      best_rf_auc)


# ==============================
# FEATURE IMPORTANCE
# ==============================

print("\n========== FEATURE IMPORTANCE ==========")

# Get feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# Get feature importance from TUNED Random Forest
importances = best_rf.feature_importances_

# Create a dataframe
feature_importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

# Sort by importance
feature_importance_df = feature_importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance_df.head(10))

# Plot feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance_df.head(10),
    x="importance",
    y="feature"
)

plt.title("Top 10 Tuned Random Forest Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# ==============================
# ROC CURVE COMPARISON
# ==============================

from sklearn.metrics import roc_curve, roc_auc_score


# Logistic Regression probabilities
lr_probabilities = model.predict_proba(X_test_processed)[:, 1]

# Random Forest probabilities
rf_probabilities = best_rf.predict_proba(X_test_processed)[:, 1]

# Calculate ROC curves
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probabilities)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probabilities)

# Calculate AUC
lr_auc = roc_auc_score(y_test, lr_probabilities)
rf_auc = roc_auc_score(y_test, rf_probabilities)

print("\n========== ROC-AUC COMPARISON ==========")
print("Logistic Regression ROC-AUC:", lr_auc)
print("Random Forest ROC-AUC:", rf_auc)

# Plot both curves
plt.figure(figsize=(8, 6))

plt.plot(
    lr_fpr,
    lr_tpr,
    label=f"Logistic Regression (AUC = {lr_auc:.2f})"
)

plt.plot(
    rf_fpr,
    rf_tpr,
    label=f"Random Forest (AUC = {rf_auc:.2f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Guess"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()

plt.show()
# ==============================
# MODEL COMPARISON
# ==============================

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Tuned Random Forest"
    ],
    "Test Accuracy": [
        accuracy,
        rf_accuracy
    ],
       "CV Accuracy": [
        lr_cv_scores.mean(),
        grid_search.best_score_
    ],
    "ROC-AUC": [
        lr_auc,
        rf_auc
    ]
})
print("\n========== MODEL COMPARISON ==========")
print(comparison)

# ==============================
# FINAL MODEL SELECTION
# ==============================

print("\n========== FINAL MODEL SELECTION ==========")

print("Logistic Regression CV Accuracy:",
      lr_cv_scores.mean())

print("Random Forest CV Accuracy:",
      rf_cv_scores.mean())

print("Tuned Random Forest CV Accuracy:",
      grid_search.best_score_)

print("\nFinal Model: Tuned Random Forest")
print("Reason: Highest Cross-Validation Accuracy")

# ==============================
# FINAL MODEL CONFUSION MATRIX
# ==============================

from sklearn.metrics import ConfusionMatrixDisplay

plt.figure(figsize=(6, 5))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    best_rf_predictions
)

plt.title("Confusion Matrix - Tuned Random Forest")

plt.tight_layout()
plt.show()
# ==============================
# MODEL PERFORMANCE VISUALIZATION
# ==============================

comparison_plot = comparison.set_index("Model")

comparison_plot.plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(title="Metric")
plt.grid(axis="y")
plt.tight_layout()

plt.show()

# ==============================
# 13. CREATE DATA SUMMARY
# ==============================

data_types = df.dtypes
missing_values = df.isnull().sum()

dataset_summary = f"""
Dataset shape after cleaning:
{df.shape}

Columns:
{df.columns.tolist()}

Data types:
{data_types}

Missing values after cleaning:
{missing_values}

Duplicate rows removed:
{duplicates_before}

Feature columns created:
title
family_size
age_group

First 5 cleaned rows:
{df.head().to_string()}

========== MODEL RESULTS ==========

Logistic Regression Test Accuracy:
{accuracy}

Logistic Regression CV Accuracy:
{lr_cv_scores.mean()}

Logistic Regression ROC-AUC:
{lr_auc}

Random Forest Test Accuracy:
{rf_accuracy}

Random Forest CV Accuracy:
{rf_cv_scores.mean()}

Random Forest ROC-AUC:
{rf_auc}

Tuned Random Forest Test Accuracy:
{best_rf_accuracy}

Tuned Random Forest CV Accuracy:
{grid_search.best_score_}

Tuned Random Forest ROC-AUC:
{best_rf_auc}

Top 10 Feature Importances:
{feature_importance_df.head(10).to_string()}
"""




# ==============================
# GEMINI ANALYSIS
# ==============================

prompt = f"""
You are an experienced data scientist.

Analyze the following Titanic dataset, preprocessing steps,
feature engineering, and machine learning results.

Identify:

1. Data quality problems
2. Missing values
3. Invalid or suspicious values
4. Data type problems
5. Useful patterns
6. Recommended preprocessing steps
7. Comparison between Logistic Regression, Random Forest,
   and Tuned Random Forest
8. Which model should be selected as the final model and why
9. Important features and what they indicate
10. Whether the model evaluation results suggest good
    generalization

Use the provided results only.
Do not invent information that is not present.

Dataset and model information:

{dataset_summary}
"""

response = None

try:
    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=prompt
    )

    print("\n========== GEMINI ANALYSIS ==========\n")
    print(response.text)

except Exception as e:
    print("\n========== GEMINI ANALYSIS ==========\n")
    print("Gemini analysis is temporarily unavailable.")
    print("Error:", e)

    # ==============================
# SAVE FINAL MODEL
# ==============================

import joblib

# Save the tuned Random Forest
joblib.dump(best_rf, "tuned_random_forest.pkl")

# Save the preprocessing pipeline
joblib.dump(preprocessor, "preprocessor.pkl")

print("\n========== MODEL SAVED ==========")
print("Tuned Random Forest saved as: tuned_random_forest.pkl")
print("Preprocessor saved as: preprocessor.pkl")