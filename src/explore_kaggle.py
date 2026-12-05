import pandas as pd

# Load the dataset (run this script from the project root folder)
df = pd.read_csv("data/raw/kaggle_intrusion/cybersecurity_intrusion_data.csv")

print("Shape (rows, columns):", df.shape)

print("\nColumn types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())

print("\nAttack vs normal (count):")
print(df["attack_detected"].value_counts())

print("\nAttack vs normal (percent):")
print((df["attack_detected"].value_counts(normalize=True) * 100).round(2))

print("\nText columns - values and counts:")
for col in ["protocol_type", "encryption_used", "browser_type"]:
    print(col, df[col].value_counts(dropna=False).to_dict())

print("\nNumeric summary:")
print(df.describe().round(2))