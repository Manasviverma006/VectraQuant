
import pandas as pd

df = pd.read_csv("data/vectraquant_synthetic_order_book.csv")
dictionary = pd.read_csv("data/vectraquant_data_dictionary.csv")
print("\n========== DATASET OVERVIEW ==========")

print("\nDataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nUnique instruments:")
print(df["symbol"].unique())

print("\nTrading dates:")
print(df["trading_date"].unique())

print("\n========== DATA DICTIONARY ==========")
print(dictionary.head(15).to_string(index=False))
