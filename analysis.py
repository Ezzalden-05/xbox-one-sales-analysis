import numpy as np
import pandas as pd

# 1. Load and inspect
df = pd.read_csv("Data/XboxOne_GameSales.csv", encoding="latin1")
print("Head:\n", df.head())
print("\nShape:", df.shape)
print("\nDtypes:\n", df.dtypes)
print("\nMissing values:\n", df.isna().sum())

# 2. Clean missing values (with justification per column)
# Publisher: fill with "Unknown" to keep sales rows without dropping 108 records.
df["Publisher"] = df["Publisher"].fillna("Unknown")
# Year: drop rows with missing Year only for time-based checks if needed;
# here we keep all rows in df_clean_year copy so Global sales analysis isn't lost.
df_year_ready = df.dropna(subset=["Year"]).copy()
df_year_ready["Year"] = df_year_ready["Year"].astype(int)

# 3. Select with loc and iloc
print("\nloc example:\n", df.loc[0:4, ["Game", "Genre", "Global"]])
print("\niloc example:\n", df.iloc[0:5, [1, 3, 9]])

# 4. Filter on at least two columns
filtered = df[(df["Global"] >= 1.0) & (df["North America"] > df["Europe"])]
print("\nFiltered count (Global >= 1.0 & NA > EU):", len(filtered))

# 5. New calculated column (North America share of Global sales)
df["NA_Share"] = np.where(df["Global"] > 0, df["North America"] / df["Global"], 0.0)

# 6. Sort and show top 5
top_5 = df.sort_values(by="Global", ascending=False).head(5)
print("\nTop 5 by Global sales:\n", top_5[["Game", "Genre", "Global", "NA_Share"]])

# 7. Groupby with at least two statistics
genre_summary = df.groupby("Genre")["Global"].agg(["count", "mean"]).sort_values(by="mean", ascending=False)
print("\nGenre summary (count & mean):\n", genre_summary.head(10))

# --- NumPy work ---
global_arr = df["Global"].to_numpy()
mean_val = np.mean(global_arr)
std_np = np.std(global_arr)          # ddof=0 by default in NumPy (population std)
std_pd = df["Global"].std()          # ddof=1 by default in Pandas (sample std)
max_val = np.max(global_arr)
max_idx = np.argmax(global_arr)

print("\nNumPy mean:", mean_val)
print("NumPy std (ddof=0):", std_np)
print("Pandas std (ddof=1):", std_pd)
print("NumPy max:", max_val, "at index:", max_idx, "Game:", df.loc[max_idx, "Game"])

# Difference between Pandas std (ddof=1, divides by n-1 for sample estimate)
# and NumPy std (ddof=0, divides by n for population) is tiny here due to n=613.

# Boolean mask / np.where for threshold labeling
df["Sales_Tier"] = np.where(global_arr >= 2.0, "Blockbuster", "Standard")
high_sales_arr = global_arr[global_arr >= 2.0]
print("Blockbuster count:", len(high_sales_arr))

# Normalize using broadcasting: (x - mean) / std
df["Global_Z"] = (global_arr - mean_val) / std_np
print("\nNormalized sample:\n", df[["Game", "Global", "Sales_Tier", "Global_Z"]].head(5))
# Verified NumPy mean, std, argmax, mask, and broadcasting normalization.
import os
os.makedirs('results', exist_ok=True)
df.groupby('Genre')['Global'].agg(['count', 'mean', 'max']).to_csv('results/summary.csv')

x = df["Global-word"].to_numpy()
df["Global_Z_np"] = (x - x.mean()) / x.std()
print(df["Global_Z_np"].head(5))
