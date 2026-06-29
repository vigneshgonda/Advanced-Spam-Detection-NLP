import joblib

# Load saved model, vectorizer, and encoder
model = joblib.load("models/best_spam_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
encoder = joblib.load("models/label_encoder.pkl")

# Test message
message = ["Congratulations! You have won a free prize. Click now"]

# Convert text to numbers
message_vector = tfidf.transform(message)

# Predict
prediction = model.predict(message_vector)

# Convert 0/1 back to ham/spam
result = encoder.inverse_transform(prediction)

print("Message:", message[0])
print("Prediction:", result[0])