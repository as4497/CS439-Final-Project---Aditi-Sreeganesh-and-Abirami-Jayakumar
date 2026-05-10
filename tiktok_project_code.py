# CS439 Project: Predicting TikTok Engagement / Virality
# Author: Aditi Sreeganesh + Abirami Jayakumar
#
# Goal:
# 1. Explore what factors are associated with higher TikTok engagement.
# 2. Predict video views using post/account characteristics.
# 3. Classify whether a TikTok is "viral" based on top-quartile view count.
#
# IMPORTANT:
# To avoid target leakage, the predictive models below DO NOT use likes, shares,
# downloads, or comments as input features when predicting views/virality.
# Those variables are engagement outcomes, so they are used for EDA only.

# =========================
# 1. Imports
# =========================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
import sklearn

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


# =========================
# 2. Load Dataset
# =========================

# Change this path if your file is stored somewhere else.
df = pd.read_csv("tiktok_dataset.csv")

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isna().sum())


# =========================
# 3. Basic Cleaning
# =========================

# Drop rows with missing key outcome values.
# The uploaded dataset has some rows with missing claim_status, transcription, and engagement metrics.
needed_cols = [
    "claim_status",
    "video_duration_sec",
    "video_transcription_text",
    "verified_status",
    "author_ban_status",
    "video_view_count",
    "video_like_count",
    "video_share_count",
    "video_download_count",
    "video_comment_count"
]

df = df.dropna(subset=needed_cols).copy()

# Remove duplicate rows if any exist.
df = df.drop_duplicates()

print("\nShape after cleaning:", df.shape)


# =========================
# 4. Feature Engineering
# =========================

# Text-based features from transcription.
df["transcription_length"] = df["video_transcription_text"].str.len()
df["word_count"] = df["video_transcription_text"].str.split().str.len()
df["avg_word_length"] = df["transcription_length"] / df["word_count"].replace(0, np.nan)

# Simple indicators from text.
df["has_question"] = df["video_transcription_text"].str.contains(r"\?", regex=True).astype(int)
df["has_exclamation"] = df["video_transcription_text"].str.contains(r"!", regex=True).astype(int)

# Hashtag count, in case the transcription/caption text contains hashtags.
df["hashtag_count"] = df["video_transcription_text"].apply(lambda x: len(re.findall(r"#\w+", str(x))))

# Engagement totals/rates for EDA.
df["total_engagement"] = (
    df["video_like_count"]
    + df["video_share_count"]
    + df["video_download_count"]
    + df["video_comment_count"]
)

# Engagement rate relative to views.
df["engagement_rate"] = df["total_engagement"] / df["video_view_count"].replace(0, np.nan)

# Log transformations reduce skew in viral-style data.
df["log_views"] = np.log1p(df["video_view_count"])
df["log_likes"] = np.log1p(df["video_like_count"])
df["log_total_engagement"] = np.log1p(df["total_engagement"])

# Viral label: top 25% of videos by view count.
viral_cutoff = df["video_view_count"].quantile(0.75)
df["viral"] = (df["video_view_count"] >= viral_cutoff).astype(int)

print("\nViral cutoff, top 25% by views:", viral_cutoff)
print(df["viral"].value_counts(normalize=True))


# =========================
# 5. Exploratory Data Analysis
# =========================

print("\nSummary statistics:")
print(df[
    [
        "video_duration_sec",
        "video_view_count",
        "video_like_count",
        "video_share_count",
        "video_download_count",
        "video_comment_count",
        "total_engagement",
        "engagement_rate",
        "transcription_length",
        "word_count",
        "hashtag_count"
    ]
].describe())

# Histograms of engagement metrics.
plt.figure(figsize=(8, 5))
sns.histplot(df["video_view_count"], bins=40)
plt.title("Distribution of Video View Count")
plt.xlabel("Views")
plt.ylabel("Number of Videos")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.histplot(df["log_views"], bins=40)
plt.title("Distribution of Log-Transformed Video Views")
plt.xlabel("log(views + 1)")
plt.ylabel("Number of Videos")
plt.tight_layout()
plt.show()

# Relationship between views and likes.
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="video_view_count",
    y="video_like_count",
    hue="claim_status",
    alpha=0.5
)
plt.title("Views vs. Likes by Claim Status")
plt.xlabel("Views")
plt.ylabel("Likes")
plt.tight_layout()
plt.show()

# Boxplot: verified vs views.
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="verified_status", y="log_views")
plt.title("Log Views by Verified Status")
plt.xlabel("Verified Status")
plt.ylabel("log(views + 1)")
plt.tight_layout()
plt.show()

# Boxplot: claim/opinion vs views.
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="claim_status", y="log_views")
plt.title("Log Views by Claim Status")
plt.xlabel("Claim Status")
plt.ylabel("log(views + 1)")
plt.tight_layout()
plt.show()

# Correlation heatmap.
numeric_cols = [
    "video_duration_sec",
    "video_view_count",
    "video_like_count",
    "video_share_count",
    "video_download_count",
    "video_comment_count",
    "total_engagement",
    "engagement_rate",
    "transcription_length",
    "word_count",
    "avg_word_length",
    "has_question",
    "has_exclamation",
    "hashtag_count"
]

plt.figure(figsize=(12, 8))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# =========================
# 6. Modeling Setup
# =========================

# These are pre-engagement features.
# We avoid using likes, shares, downloads, comments, or total_engagement as predictors
# because those are outcomes of engagement.
numeric_features = [
    "video_duration_sec",
    "transcription_length",
    "word_count",
    "avg_word_length",
    "has_question",
    "has_exclamation",
    "hashtag_count"
]

categorical_features = [
    "claim_status",
    "verified_status",
    "author_ban_status"
]

text_feature = "video_transcription_text"

X = df[numeric_features + categorical_features + [text_feature]]
y_reg = df["log_views"]
y_clf = df["viral"]

# Preprocessor for numeric, categorical, and text features.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("text", TfidfVectorizer(max_features=300, stop_words="english"), text_feature)
    ]
)


# =========================
# 7. Regression Models
# Predict log(video_view_count + 1)
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_reg,
    test_size=0.2,
    random_state=42
)

regression_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest Regressor": RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )
}

regression_results = []

for name, model in regression_models.items():
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipe.fit(X_train, y_train)
    pred_log = pipe.predict(X_test)

    # Metrics on log scale.
    log_rmse = np.sqrt(mean_squared_error(y_test, pred_log))
    log_r2 = r2_score(y_test, pred_log)

    # Convert predictions back to original views scale.
    pred_views = np.expm1(pred_log)
    true_views = np.expm1(y_test)

    mae_views = mean_absolute_error(true_views, pred_views)
    rmse_views = np.sqrt(mean_squared_error(true_views, pred_views))
    r2_views = r2_score(true_views, pred_views)

    regression_results.append(
        {
            "Model": name,
            "Log RMSE": log_rmse,
            "Log R2": log_r2,
            "MAE Views": mae_views,
            "RMSE Views": rmse_views,
            "R2 Views": r2_views
        }
    )

regression_results_df = pd.DataFrame(regression_results)
print("\nRegression Results:")
print(regression_results_df.sort_values("Log RMSE"))


# =========================
# 8. Classification Models
# Predict whether a video is viral
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_clf,
    test_size=0.2,
    random_state=42,
    stratify=y_clf
)

classification_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest Classifier": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        n_jobs=-1
    )
}

classification_results = []

best_clf_name = None
best_clf_pipe = None
best_f1 = -1

for name, model in classification_models.items():
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds)
    rec = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    classification_results.append(
        {
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1
        }
    )

    if f1 > best_f1:
        best_f1 = f1
        best_clf_name = name
        best_clf_pipe = pipe

classification_results_df = pd.DataFrame(classification_results)
print("\nClassification Results:")
print(classification_results_df.sort_values("F1", ascending=False))

print("\nBest classification model:", best_clf_name)
best_preds = best_clf_pipe.predict(X_test)

##Output Predictions
prediction_output = X_test.copy()

prediction_output["actual_viral"] = y_test.values
prediction_output["predicted_viral"] = best_preds

# Add predicted probability of being viral, if the model supports it
if hasattr(best_clf_pipe.named_steps["model"], "predict_proba"):
    prediction_output["predicted_viral_probability"] = best_clf_pipe.predict_proba(X_test)[:, 1]

prediction_output.to_csv("viral_predictions.csv", index=False)

print("\nSaved viral predictions to viral_predictions.csv")
print("\nSample predictions:")
print(prediction_output.head())

print("\nClassification Report:")
print(classification_report(y_test, best_preds))

cm = confusion_matrix(y_test, best_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Viral", "Viral"],
    yticklabels=["Not Viral", "Viral"]
)
plt.title(f"Confusion Matrix: {best_clf_name}")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# =========================
# 9. Feature Importance for Random Forest Classifier
# =========================

# Fit a final random forest classifier and extract feature importances.
rf_pipe = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

rf_pipe.fit(X_train, y_train)

# Get transformed feature names.
feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_

importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importances
    }
).sort_values("Importance", ascending=False)

print("\nTop 20 Feature Importances:")
print(importance_df.head(20))

plt.figure(figsize=(10, 6))
sns.barplot(
    data=importance_df.head(20),
    x="Importance",
    y="Feature"
)
plt.title("Top 20 Features for Predicting Viral Videos")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# =========================
# 10. Optional: Engagement Outcome EDA
# =========================

# This section is NOT used for prediction because it would create target leakage.
# It is useful for analysis/discussion because it shows how engagement variables relate.

eda_corr_cols = [
    "video_view_count",
    "video_like_count",
    "video_share_count",
    "video_download_count",
    "video_comment_count",
    "total_engagement",
    "engagement_rate"
]

print("\nCorrelations among engagement outcomes:")
print(df[eda_corr_cols].corr())

plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df,
    x="video_view_count",
    y="total_engagement",
    hue="viral",
    alpha=0.5
)
plt.title("Views vs. Total Engagement")
plt.xlabel("Views")
plt.ylabel("Total Engagement")
plt.tight_layout()
plt.show()


# =========================
# 11. Save Processed Data and Results
# =========================

df.to_csv("tiktok_processed_project_data.csv", index=False)
regression_results_df.to_csv("regression_results.csv", index=False)
classification_results_df.to_csv("classification_results.csv", index=False)
importance_df.to_csv("feature_importances.csv", index=False)

print("\nSaved files:")
print("- tiktok_processed_project_data.csv")
print("- regression_results.csv")
print("- classification_results.csv")
print("- feature_importances.csv")
print("- viral_predictions.csv")