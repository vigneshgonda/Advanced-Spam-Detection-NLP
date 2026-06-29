import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob

# Load cleaned dataset
df = pd.read_csv("data/processed/spam_cleaned.csv")

# Display first 5 rows
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Label distribution
print("\nSpam vs Ham Count:")
print(df["label"].value_counts())

# Spam vs Ham count plot
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="label")
plt.title("Spam vs Ham Distribution")
plt.xlabel("Message Type")
plt.ylabel("Number of Messages")
plt.savefig("outputs/figures/spam_vs_ham.png")
plt.show()

# Add new text features
df["num_characters"] = df["message"].apply(len)
df["num_words"] = df["message"].apply(lambda x: len(x.split()))
df["num_sentences"] = df["message"].apply(lambda x: len(TextBlob(x).sentences))

print("\nNew Features Added Successfully!\n")
print(df.head())

# Save dataset with new features
df.to_csv("data/processed/spam_with_features.csv", index=False)

print("\nFeature dataset saved successfully!") 
# =====================================================
# Statistical Summary
# =====================================================

print("\n==============================")
print("Overall Statistics")
print("==============================")
print(df.describe())

print("\n==============================")
print("Ham Messages Statistics")
print("==============================")
print(
    df[df["label"] == "ham"][
        ["num_characters", "num_words", "num_sentences"]
    ].describe()
)

print("\n==============================")
print("Spam Messages Statistics")
print("==============================")
print(
    df[df["label"] == "spam"][
        ["num_characters", "num_words", "num_sentences"]
    ].describe()
)
# =====================================================
# Character Count Boxplot
# =====================================================

plt.figure(figsize=(7,5))

sns.boxplot(
    data=df,
    x="label",
    y="num_characters"
)

plt.title("Spam vs Ham - Character Count")
plt.xlabel("Message Type")
plt.ylabel("Character Count")

plt.savefig("outputs/figures/character_boxplot.png")

plt.show()