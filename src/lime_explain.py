import joblib
import pandas as pd
from lime.lime_text import LimeTextExplainer

model = joblib.load("models/best_spam_model.pkl")
tfidf = joblib.load("models/tfidf_vectorizer.pkl")
encoder = joblib.load("models/label_encoder.pkl")

class_names = list(encoder.classes_)

def predict_proba(texts):
    vectors = tfidf.transform(texts)

    if hasattr(model, "predict_proba"):
        return model.predict_proba(vectors)
    else:
        decision = model.decision_function(vectors)
        import numpy as np
        probs_spam = 1 / (1 + np.exp(-decision))
        probs_ham = 1 - probs_spam
        return np.vstack([probs_ham, probs_spam]).T

explainer = LimeTextExplainer(class_names=class_names)

message = "Congratulations! You won a free prize. Click now."

exp = explainer.explain_instance(
    message,
    predict_proba,
    num_features=10
)

exp.save_to_file("outputs/reports/lime_explanation.html")

print("LIME explanation saved successfully!")