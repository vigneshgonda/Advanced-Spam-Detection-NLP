# =====================================================
# Advanced Spam Detection NLP Project
# Step 1: Load Dataset
# =====================================================

import pandas as pd

# Load the dataset
df = pd.read_csv("data/raw/spam.csv", encoding="latin-1")

# Display the first 5 rows
print(df.head())