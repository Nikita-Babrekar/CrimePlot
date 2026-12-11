
from utils.cleaning import (
    load_dataset,
    clean_dataset,
    save_cleaned_data
)

# Load raw dataset
df = load_dataset("data/crime_data.csv")

# Clean dataset
cleaned_df, report = clean_dataset(df)

# Save cleaned dataset
save_cleaned_data(
    cleaned_df,
    "data/cleaned_crime_data.csv"
)

print("\n========== DATA QUALITY REPORT ==========")

for key, value in report.items():
    print(f"{key}: {value}")

print("\n========== CLEANED DATA PREVIEW ==========")

print(cleaned_df.head())

print("\n========== CRIME CATEGORY SUMMARY ==========")

print(cleaned_df["Primary Type"].value_counts().head(10))

print("\nCleaned dataset saved successfully!")
