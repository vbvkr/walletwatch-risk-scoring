"""Step 1: look at the data before training anything."""
from common import ADDRESS, LABEL, TIME, feature_columns, load_data

df = load_data()
print("Rows:", len(df), "| Wallets:", df[ADDRESS].nunique())
print("Time steps:", df[TIME].min(), "to", df[TIME].max())
print("Missing values:", int(df.isna().sum().sum()))
print("\nWallets per class (1 = illicit, 2 = licit, 3 = unknown):")
print(df.drop_duplicates(ADDRESS)[LABEL].value_counts().sort_index().to_string())
print("\nFeatures:", feature_columns(df))
