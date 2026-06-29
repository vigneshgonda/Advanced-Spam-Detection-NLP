import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

# Load data
df = pd.read_csv("data/processed/spam_preprocessed.csv")
df["transformed_message"] = df["transformed_message"].fillna("")

encoder = LabelEncoder()
y = encoder.fit_transform(df["label"])

X = df["transformed_message"]

# Tokenization
tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(X)

sequences = tokenizer.texts_to_sequences(X)
X_pad = pad_sequences(sequences, maxlen=100)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_pad, y, test_size=0.2, random_state=42
)

# Build LSTM model
model = Sequential()
model.add(Embedding(input_dim=5000, output_dim=64))
model.add(LSTM(64))
model.add(Dropout(0.5))
model.add(Dense(1, activation="sigmoid"))

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

# Train model
model.fit(
    X_train,
    y_train,
    epochs=5,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Predict
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)

print("LSTM Accuracy:", accuracy_score(y_test, y_pred))
print("LSTM Precision:", precision_score(y_test, y_pred))
print("LSTM Recall:", recall_score(y_test, y_pred))
print("LSTM F1 Score:", f1_score(y_test, y_pred))

# Save model
model.save("models/lstm_spam_model.keras")

print("LSTM model saved successfully!")