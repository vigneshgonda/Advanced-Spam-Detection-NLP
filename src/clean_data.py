import pandas as pd

# Load raw dataset
df = pd.read_csv("data/raw/spam.csv", encoding="latin-1")

# Remove unnecessary columns
df = df.drop(columns=["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"])

# Rename columns
df = df.rename(columns={"v1": "label", "v2": "message"})

# Save cleaned dataset
df.to_csv("data/processed/spam_cleaned.csv", index=False)

print(df.head())
print("Data cleaned and saved successfully!")