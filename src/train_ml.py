import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("data/processed/spam_preprocessed.csv")
df["transformed_message"] = df["transformed_message"].fillna("")

# Encode label
encoder = LabelEncoder()
df["label_encoded"] = encoder.fit_transform(df["label"])

X = df["transformed_message"]
y = df["label_encoded"]

# TF-IDF
tfidf = TfidfVectorizer(max_features=3000)
X_tfidf = tfidf.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42
)

# Models
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = []

best_model = None
best_f1 = 0
best_model_name = ""

# Train and evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    results.append([name, accuracy, precision, recall, f1])

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

# Show results
results_df = pd.DataFrame(
    results,
    columns=["Model", "Accuracy", "Precision", "Recall", "F1 Score"]
)

print("\nModel Comparison:\n")
print(results_df)

print(f"\nBest Model: {best_model_name}")
print(f"Best F1 Score: {best_f1}")

# Save best model, vectorizer, encoder
joblib.dump(best_model, "models/best_spam_model.pkl")
joblib.dump(tfidf, "models/tfidf_vectorizer.pkl")
joblib.dump(encoder, "models/label_encoder.pkl")

# Save results
results_df.to_csv("outputs/reports/ml_model_comparison.csv", index=False)

print("\nBest model, vectorizer, encoder, and report saved successfully!")