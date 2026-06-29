import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_curve, auc

# Load dataset
df = pd.read_csv("data/processed/spam_preprocessed.csv")
df["transformed_message"] = df["transformed_message"].fillna("")

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(df["label"])

# Load vectorizer and model
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/best_spam_model.pkl")

X = tfidf.transform(df["transformed_message"])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# SVM decision scores
y_scores = model.decision_function(X_test)

# ROC
fpr, tpr, thresholds = roc_curve(y_test, y_scores)
roc_auc = auc(fpr, tpr)

# Plot
plt.figure(figsize=(7, 5))
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig("outputs/figures/roc_curve.png")
plt.show()

print("ROC Curve saved successfully!")