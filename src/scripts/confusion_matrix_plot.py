import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data/processed/spam_preprocessed.csv")

# Remove missing values
df["transformed_message"] = df["transformed_message"].fillna("")

# Encode labels
encoder = LabelEncoder()
y = encoder.fit_transform(df["label"])

# Load TF-IDF vectorizer
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
X = tfidf.transform(df["transformed_message"])

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Load Best Model
model = joblib.load("models/best_spam_model.pkl")

# Prediction
y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

# Plot
plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham","Spam"],
    yticklabels=["Ham","Spam"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/figures/confusion_matrix.png")

plt.show()

print("Confusion Matrix saved successfully!")