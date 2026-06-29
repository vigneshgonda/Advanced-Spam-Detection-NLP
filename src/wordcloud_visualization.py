import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Load dataset
df = pd.read_csv("data/processed/spam_preprocessed.csv")

# Combine all spam messages
spam_text = " ".join(df[df["label"] == "spam"]["transformed_message"])

# Generate WordCloud
wordcloud = WordCloud(
    width=900,
    height=500,
    background_color="white"
).generate(spam_text)

# Plot
plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Spam Message WordCloud")

# Save
plt.savefig("outputs/figures/spam_wordcloud.png")

plt.show()

print("Spam WordCloud saved successfully!")