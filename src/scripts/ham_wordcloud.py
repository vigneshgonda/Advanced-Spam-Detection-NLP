import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("data/processed/spam_preprocessed.csv")

# Combine all ham messages
ham_text = " ".join(df[df["label"] == "ham"]["transformed_message"].fillna("").astype(str))

# Generate WordCloud
wordcloud = WordCloud(
    width=900,
    height=500,
    background_color="white"
).generate(ham_text)

# Display
plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Ham Message WordCloud")

# Save image
plt.savefig("outputs/figures/ham_wordcloud.png")

plt.show()

print("Ham WordCloud saved successfully!")