# ============================================================
# CUSTOMER CHURN PREDICTION SYSTEM
# Complete Machine Learning Project
# ============================================================

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/customer_churn_dataset-testing-master(1).csv"

OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n" + "=" * 70)
print("1. LOADING DATASET")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print("\nFirst 5 records:")
print(df.head())

print("\nLast 5 records:")
print(df.tail())

print("\nRandom 5 records:")
print(df.sample(5, random_state=42))

print("\nDataset shape:")
print(df.shape)

print("\nNumber of customers:", len(df))

print("\nColumn names:")
print(df.columns.tolist())


# ============================================================
# 3. BASIC DATA INSPECTION
# ============================================================

print("\n" + "=" * 70)
print("2. BASIC DATA INSPECTION")
print("=" * 70)

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate records:")
print(df.duplicated().sum())

print("\nUnique values:")
print(df.nunique())

print("\nNumerical summary:")
print(df.describe())

print("\nCategorical summary:")
print(df.describe(include="object"))


# ============================================================
# 4. TARGET VARIABLE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("3. CHURN DISTRIBUTION")
print("=" * 70)

print("\nChurn counts:")
print(df["Churn"].value_counts())

print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True) * 100)

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="Churn"
)

plt.title("Customer Churn Distribution")
plt.xlabel("Churn (0 = Stayed, 1 = Churned)")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "churn_distribution.png")
)
plt.close()


# ============================================================
# 5. DATA CLEANING
# ============================================================

print("\n" + "=" * 70)
print("4. DATA CLEANING")
print("=" * 70)

# Remove CustomerID because it is only an identifier
df = df.drop(columns=["CustomerID"])

# Remove duplicate rows
duplicate_count = df.duplicated().sum()

if duplicate_count > 0:
    df = df.drop_duplicates()

print("Duplicates removed:", duplicate_count)

# Make sure Churn is numeric
df["Churn"] = pd.to_numeric(
    df["Churn"],
    errors="coerce"
)

# Remove rows with invalid target
df = df.dropna(subset=["Churn"])

# Convert target to integer
df["Churn"] = df["Churn"].astype(int)

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# ============================================================
# 6. EXPLORATORY DATA ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("5. EXPLORATORY DATA ANALYSIS")
print("=" * 70)

numeric_features = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction"
]

categorical_features = [
    "Gender",
    "Subscription Type",
    "Contract Length"
]


# ------------------------------------------------------------
# Churn rate by numerical variables
# ------------------------------------------------------------

for feature in numeric_features:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="Churn",
        y=feature
    )

    plt.title(f"{feature} vs Churn")
    plt.xlabel("Churn")
    plt.ylabel(feature)

    plt.tight_layout()

    filename = (
        feature.lower()
        .replace(" ", "_")
        + "_vs_churn.png"
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename)
    )

    plt.close()


# ------------------------------------------------------------
# Churn rate by categorical variables
# ------------------------------------------------------------

for feature in categorical_features:

    churn_rate = (
        df.groupby(feature)["Churn"]
        .mean()
        .sort_values(ascending=False)
    )

    print(f"\nChurn rate by {feature}:")
    print(churn_rate)

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x=churn_rate.index,
        y=churn_rate.values
    )

    plt.title(f"Churn Rate by {feature}")
    plt.xlabel(feature)
    plt.ylabel("Churn Rate")

    plt.xticks(rotation=20)

    plt.tight_layout()

    filename = (
        feature.lower()
        .replace(" ", "_")
        + "_churn_rate.png"
    )

    plt.savefig(
        os.path.join(OUTPUT_DIR, filename)
    )

    plt.close()


# ============================================================
# 7. CORRELATION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("6. CORRELATION ANALYSIS")
print("=" * 70)

correlation = df[numeric_features + ["Churn"]].corr()

print("\nCorrelation with Churn:")

print(
    correlation["Churn"]
    .sort_values(ascending=False)
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_matrix.png")
)

plt.close()


# ============================================================
# 8. FEATURE / TARGET SEPARATION
# ============================================================

print("\n" + "=" * 70)
print("7. FEATURE AND TARGET SEPARATION")
print("=" * 70)

X = df.drop(columns=["Churn"])
y = df["Churn"]

print("Feature shape:", X.shape)
print("Target shape:", y.shape)


# ============================================================
# 9. TRAIN TEST SPLIT
# ============================================================

print("\n" + "=" * 70)
print("8. TRAIN TEST SPLIT")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining churn distribution:")
print(y_train.value_counts(normalize=True))

print("\nTesting churn distribution:")
print(y_test.value_counts(normalize=True))


# ============================================================
# 10. PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("9. FEATURE PREPROCESSING")
print("=" * 70)

# Numerical pipeline
numeric_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# Categorical pipeline
categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            numeric_transformer,
            numeric_features
        ),
        (
            "cat",
            categorical_transformer,
            categorical_features
        )
    ]
)


# ============================================================
# 11. DEFINE MACHINE LEARNING MODELS
# ============================================================

print("\n" + "=" * 70)
print("10. DEFINING MACHINE LEARNING MODELS")
print("=" * 70)

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000
        ),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

    "Support Vector Machine":
        SVC(
            probability=True,
            random_state=42
        ),

    "K-Nearest Neighbors":
        KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        )
}


# ============================================================
# 12. TRAIN MODELS
# ============================================================

results = []

trained_models = {}

for model_name, model in models.items():

    print("\n" + "-" * 60)
    print("Training:", model_name)
    print("-" * 60)

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            )
        ]
    )

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    results.append(
        {
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        }
    )

    trained_models[model_name] = pipeline


# ============================================================
# 13. MODEL COMPARISON
# ============================================================

print("\n" + "=" * 70)
print("11. MODEL COMPARISON")
print("=" * 70)

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\n")
print(results_df)

results_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.csv"
    ),
    index=False
)


# Plot comparison
results_plot = results_df.set_index("Model")

results_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Machine Learning Model Comparison")

plt.ylabel("Score")

plt.ylim(0, 1)

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "model_comparison.png"
    )
)

plt.close()


# ============================================================
# 14. SELECT BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[
    best_model_name
]

print("\nBest Model:", best_model_name)


# ============================================================
# 15. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("12. CONFUSION MATRIX")
print("=" * 70)

best_predictions = best_model.predict(
    X_test
)

cm = confusion_matrix(
    y_test,
    best_predictions
)

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Predicted Stay",
        "Predicted Churn"
    ],
    yticklabels=[
        "Actual Stay",
        "Actual Churn"
    ]
)

plt.title(
    f"Confusion Matrix - {best_model_name}"
)

plt.xlabel("Prediction")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "confusion_matrix.png"
    )
)

plt.close()


# ============================================================
# 16. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("13. FEATURE IMPORTANCE")
print("=" * 70)

rf_pipeline = trained_models[
    "Random Forest"
]

rf_model = rf_pipeline.named_steps[
    "model"
]

rf_preprocessor = rf_pipeline.named_steps[
    "preprocessor"
]

# Get transformed feature names
feature_names = (
    rf_preprocessor
    .get_feature_names_out()
)

importance_values = (
    rf_model.feature_importances_
)

feature_importance = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importance_values
    }
)

feature_importance = (
    feature_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
)

print("\nTop Features:")
print(
    feature_importance.head(20)
)

feature_importance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "feature_importance.csv"
    ),
    index=False
)

plt.figure(figsize=(12, 8))

top_features = feature_importance.head(15)

sns.barplot(
    data=top_features,
    x="Importance",
    y="Feature"
)

plt.title(
    "Top 15 Feature Importances - Random Forest"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "feature_importance.png"
    )
)

plt.close()


# ============================================================
# 17. HYPERPARAMETER TUNING
# ============================================================

print("\n" + "=" * 70)
print("14. HYPERPARAMETER TUNING - RANDOM FOREST")
print("=" * 70)

rf_pipeline_for_grid = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "model",
            RandomForestClassifier(
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

param_grid = {
    "model__n_estimators": [
        100,
        200
    ],

    "model__max_depth": [
        None,
        10,
        20
    ],

    "model__min_samples_split": [
        2,
        5
    ],

    "model__min_samples_leaf": [
        1,
        2
    ]
}


grid_search = GridSearchCV(
    estimator=rf_pipeline_for_grid,
    param_grid=param_grid,
    cv=3,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(
    X_train,
    y_train
)

print("\nBest Parameters:")
print(grid_search.best_params_)

print(
    "\nBest Cross Validation F1 Score:",
    grid_search.best_score_
)

tuned_model = grid_search.best_estimator_

tuned_predictions = tuned_model.predict(
    X_test
)

tuned_accuracy = accuracy_score(
    y_test,
    tuned_predictions
)

tuned_precision = precision_score(
    y_test,
    tuned_predictions,
    zero_division=0
)

tuned_recall = recall_score(
    y_test,
    tuned_predictions,
    zero_division=0
)

tuned_f1 = f1_score(
    y_test,
    tuned_predictions,
    zero_division=0
)

print("\nTuned Model Performance:")
print("Accuracy :", round(tuned_accuracy, 4))
print("Precision:", round(tuned_precision, 4))
print("Recall   :", round(tuned_recall, 4))
print("F1 Score :", round(tuned_f1, 4))


# ============================================================
# 18. SAVE FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("15. SAVING MODEL")
print("=" * 70)

joblib.dump(
    tuned_model,
    os.path.join(
        MODEL_DIR,
        "customer_churn_model.pkl"
    )
)

print(
    "Model saved as:",
    "models/customer_churn_model.pkl"
)


# ============================================================
# 19. SAVE DATA SUMMARY
# ============================================================

summary = {
    "Total Customers": len(df),
    "Total Features": len(X.columns),
    "Training Records": len(X_train),
    "Testing Records": len(X_test),
    "Churned Customers": int(y.sum()),
    "Stayed Customers": int((y == 0).sum()),
    "Best Initial Model": best_model_name,
    "Tuned Model": "Random Forest"
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "project_summary.csv"
    ),
    index=False
)


# ============================================================
# 20. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 70)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nFinal Model: Random Forest")

print("\nTuned Random Forest Results:")
print(
    f"Accuracy : {tuned_accuracy:.4f}"
)

print(
    f"Precision: {tuned_precision:.4f}"
)

print(
    f"Recall   : {tuned_recall:.4f}"
)

print(
    f"F1 Score : {tuned_f1:.4f}"
)

print("\nGenerated files are available in:")
print("outputs/")

print("\nSaved model:")
print("models/customer_churn_model.pkl")

print("\nYou can now run predict_customer.py")