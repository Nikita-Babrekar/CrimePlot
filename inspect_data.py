
import pandas as pd

df = pd.read_csv("data/crime_data.csv")

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nFIRST 5 RECORDS")
print(df.head())

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nCRIME CATEGORIES")
print(df["Primary Type"].value_counts().head(10))

print("\nDATE RANGE")
print(df["Date"].min())
print(df["Date"].max())
