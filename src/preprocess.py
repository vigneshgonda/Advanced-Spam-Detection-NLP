import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download NLTK data (runs only the first time)
nltk.download("punkt")
nltk.download("stopwords")

# Create stemmer
ps = PorterStemmer()

# Load dataset
df = pd.read_csv("data/processed/spam_cleaned.csv")

# Function to clean text
def transform_text(text):

    # Convert to lowercase
    text = text.lower()

    # Tokenize
    text = nltk.word_tokenize(text)

    # Keep only letters and numbers
    y = []
    for word in text:
        if word.isalnum():
            y.append(word)

    # Remove stopwords and punctuation
    text = y[:]
    y.clear()

    for word in text:
        if word not in stopwords.words("english") and word not in string.punctuation:
            y.append(word)

    # Stemming
    text = y[:]
    y.clear()

    for word in text:
        y.append(ps.stem(word))

    return " ".join(y)

# Apply preprocessing
df["transformed_message"] = df["message"].apply(transform_text)

# Display results
print(df[["label", "message", "transformed_message"]].head())

# Save processed dataset
df.to_csv("data/processed/spam_preprocessed.csv", index=False)

print("\nPreprocessing completed successfully!")