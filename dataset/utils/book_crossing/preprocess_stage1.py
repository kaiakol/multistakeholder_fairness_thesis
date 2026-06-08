"""
Book-Crossing dataset pre-flight filtering check (Stage 1).
Verifies the dataset is large enough to be viable for CIPFRS reranking experiments.
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
LOAD_KWARGS = dict(sep=";", encoding="latin-1", quotechar='"')

# Load the raw CSVs
print("STAGE 1 - Book-Crossing pre-flight filtering check")


print("\n[1] Loading raw files …")
users_raw = pd.read_csv(
    os.path.join(DATA_DIR, "BX-Users.csv"),
    **LOAD_KWARGS,
)
books_raw = pd.read_csv(
    os.path.join(DATA_DIR, "BX-Books.csv"),
    **LOAD_KWARGS,
    on_bad_lines="skip",
)
ratings_raw = pd.read_csv(
    os.path.join(DATA_DIR, "BX-Book-Ratings.csv"),
    **LOAD_KWARGS,
)

# Normalise column names (strip surrounding quotes that some pandas versions keep)
users_raw.columns = users_raw.columns.str.strip('"')
books_raw.columns  = books_raw.columns.str.strip('"')
ratings_raw.columns = ratings_raw.columns.str.strip('"')

print(f"  Raw users   : {len(users_raw):>8,}")
print(f"  Raw books   : {len(books_raw):>8,}")
print(f"  Raw ratings : {len(ratings_raw):>8,}")

# Drop implicit ratings (Book-Rating = 0)
print("\n[2] Dropping implicit ratings (Book-Rating == 0) …")
n_before = len(ratings_raw)
ratings = ratings_raw[ratings_raw["Book-Rating"] != 0].copy()
n_after = len(ratings)
pct_dropped = (n_before - n_after) / n_before * 100
print(f"  Remaining ratings : {n_after:>8,}")
print(f"  Dropped           : {n_before - n_after:>8,}  ({pct_dropped:.1f}%)")

# Filter users by age (drop NULL / < 5 / > 100)
print("\n[3] Filtering users by age (drop NULL / < 5 / > 100) …")
users = users_raw.copy()

# Book-Crossing stores missing ages as the string "NULL"
users["Age"] = pd.to_numeric(users["Age"].replace("NULL", np.nan), errors="coerce")

n_all_users = len(users)
users = users[users["Age"].notna() & (users["Age"] >= 5) & (users["Age"] <= 100)]
n_remaining_users = len(users)
print(f"  Users dropped     : {n_all_users - n_remaining_users:>8,}")
print(f"  Users remaining   : {n_remaining_users:>8,}")

# Join ratings with filtered user set (inner join)
print("\n[4] Inner-joining ratings with filtered user set")
ratings = ratings[ratings["User-ID"].isin(users["User-ID"])].copy()
print(f"  Remaining ratings : {len(ratings):>8,}")

# Iterative 5-core filtering
print("\n[5] Iterative 5-core filtering")
K = 5
iteration = 0
while True:
    iteration += 1
    n_start = len(ratings)

    # Remove users with < k ratings
    user_counts = ratings["User-ID"].value_counts()
    valid_users = user_counts[user_counts >= K].index
    ratings = ratings[ratings["User-ID"].isin(valid_users)]

    # Remove items with < k ratings
    item_counts = ratings["ISBN"].value_counts()
    valid_items = item_counts[item_counts >= K].index
    ratings = ratings[ratings["ISBN"].isin(valid_items)]

    n_end = len(ratings)
    if n_end == n_start:
        print(f"  Stable after {iteration} iteration(s)")
        break

users = users[users["User-ID"].isin(ratings["User-ID"])]
books = books_raw[books_raw["ISBN"].isin(ratings["ISBN"])].copy()

n_users_core = ratings["User-ID"].nunique()
n_items_core = ratings["ISBN"].nunique()
n_ratings_core = len(ratings)
print(f"  Final users       : {n_users_core:>8,}")
print(f"  Final items       : {n_items_core:>8,}")
print(f"  Final ratings     : {n_ratings_core:>8,}")

# Statistics after core filtering
print("\n[6] Final dataset statistics …")
density = n_ratings_core / (n_users_core * n_items_core) * 100
ratings_per_user = ratings.groupby("User-ID").size()
ratings_per_item = ratings.groupby("ISBN").size()

print(f"  Users             : {n_users_core:>8,}")
print(f"  Items             : {n_items_core:>8,}")
print(f"  Ratings           : {n_ratings_core:>8,}")
print(f"  Density           : {density:>11.4f}%")
print(f"  Ratings/user  mean: {ratings_per_user.mean():>11.2f}  median: {ratings_per_user.median():.1f}")
print(f"  Ratings/item  mean: {ratings_per_item.mean():>11.2f}  median: {ratings_per_item.median():.1f}")

# Age distribution of remaining users
print("\n[7] Age distribution of remaining users")
age_bins   = [5,  18,  25,  35,  45,  55,  65, 101]
age_labels = ["5-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"]

users["age_group_hist"] = pd.cut(
    users["Age"], bins=age_bins, labels=age_labels, right=False
)
hist = users["age_group_hist"].value_counts().reindex(age_labels, fill_value=0)

print(f"  {'Bin':<8}  {'Count':>7}  {'%':>6}")
print(f"  {'-'*8}  {'-'*7}  {'-'*6}")
for label, count in hist.items():
    pct = count / n_users_core * 100
    print(f"  {label:<8}  {count:>7,}  {pct:>5.1f}%")

young = users[users["Age"] <= 34]
adult = users[(users["Age"] >= 35) & (users["Age"] <= 99)]
n_young = len(young)
n_adult = len(adult)
pct_young = n_young / n_users_core * 100
pct_adult = n_adult / n_users_core * 100
print(f"\n  Fairness split (young <=34 vs adult 35-99):")
print(f"    Young (0-34)  : {n_young:>6,}  ({pct_young:.1f}%)")
print(f"    Adult (35-99) : {n_adult:>6,}  ({pct_adult:.1f}%)")

# Summary
print("\n[8] Viability thresholds")
t_ratings = n_ratings_core >= 50_000
t_groups  = (n_young >= 1_000) and (n_adult >= 1_000)
t_density = density >= 0.2

def verdict(ok): return "PASS" if ok else "FAIL"

print(f"  Ratings >= 50,000          : {n_ratings_core:>8,}   ->  {verdict(t_ratings)}")
print(f"  Both age groups >= 1,000   : young={n_young:,}, adult={n_adult:,}  ->  {verdict(t_groups)}")
print(f"  Density >= 0.2%            : {density:.4f}%     ->  {verdict(t_density)}")

overall = t_ratings and t_groups and t_density
print(f"  OVERALL VERDICT: {'PASS' if overall else 'FAIL'}")

# Save files
print("\nSaving intermediate files …")

ratings.to_csv(os.path.join(DATA_DIR, "filtered_ratings.csv"), index=False)
users.drop(columns=["age_group_hist"]).to_csv(
    os.path.join(DATA_DIR, "filtered_users.csv"), index=False
)
books.to_csv(os.path.join(DATA_DIR, "filtered_books.csv"), index=False)

for fname in ("filtered_ratings.csv", "filtered_users.csv", "filtered_books.csv"):
    size_kb = os.path.getsize(os.path.join(DATA_DIR, fname)) / 1024
    print(f"  {fname:<28}  {size_kb:>8.1f} KB")
