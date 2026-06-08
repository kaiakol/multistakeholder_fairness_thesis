"""
Book-Crossing dataset -> RecBole atomic file conversion.
Reads filtered_ratings.csv, filtered_users.csv, filtered_books.csv produced by Stage 1.
"""

import os
import pandas as pd
import numpy as np

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR  = os.path.join(DATA_DIR, "..", "output", "recbole", "book-crossing")
os.makedirs(OUT_DIR, exist_ok=True)


print("Book-Crossing -> RecBole atomic file conversion")

# Load the filtered CSVs
print("\nLoading filtered files from Stage 1 ...")
ratings = pd.read_csv(os.path.join(DATA_DIR, "filtered_ratings.csv"))
users   = pd.read_csv(os.path.join(DATA_DIR, "filtered_users.csv"))
books   = pd.read_csv(os.path.join(DATA_DIR, "filtered_books.csv"),
                      low_memory=False)

print(f"  Ratings : {len(ratings):>7,}")
print(f"  Users   : {len(users):>7,}")
print(f"  Books   : {len(books):>7,}")

# book-crossing.inter
inter = ratings[["User-ID", "ISBN", "Book-Rating"]].copy()
inter.columns = ["user_id:token", "item_id:token", "rating:float"]
print(f"  (inter will be finalised after item/user cleaning)")
print(f"  Columns : {list(inter.columns)}")

# book-crossing.user
user_out = users[["User-ID", "Age", "Location"]].copy()

# age_group: young if age <= 34, else adult
user_out["age_group"] = user_out["Age"].apply(
    lambda a: "young" if a <= 34 else "adult"
)

# Clean location: strip whitespace, replace tabs/newlines
user_out["Location"] = (
    user_out["Location"]
    .fillna("unknown")
    .str.replace(r"[\t\n\r]", " ", regex=True)
    .str.strip()
)

user_out = user_out[["User-ID", "Age", "age_group", "Location"]]
user_out.columns = ["user_id:token", "age:float", "age_group:token", "location:token"]

user_path = os.path.join(OUT_DIR, "book-crossing.user")
user_out.to_csv(user_path, sep="\t", index=False)
print(f"  Rows    : {len(user_out):>7,}")
print(f"  Columns : {list(user_out.columns)}")
print(f"  young   : {(user_out['age_group:token'] == 'young').sum():>7,}")
print(f"  adult   : {(user_out['age_group:token'] == 'adult').sum():>7,}")

# book-crossing.item
known_isbns = set(books["ISBN"].unique())
n_orphan = ratings["ISBN"].nunique() - len(set(ratings["ISBN"].unique()) & known_isbns)
ratings = ratings[ratings["ISBN"].isin(known_isbns)].copy()
print(f"  Dropped orphan ISBNs (no book metadata) : {n_orphan}")
print(f"  Ratings after orphan drop               : {len(ratings):,}")

item_out = books[books["ISBN"].isin(ratings["ISBN"].unique())][
    ["ISBN", "Book-Title", "Book-Author", "Year-Of-Publication", "Publisher"]
].copy()

# Clean title (token_seq: no tabs or newlines)
item_out["Book-Title"] = (
    item_out["Book-Title"]
    .fillna("unknown")
    .str.replace(r"[\t\n\r]", " ", regex=True)
    .str.strip()
)

# Author / Publisher: fill missing with "unknown"
item_out["Book-Author"] = (
    item_out["Book-Author"]
    .fillna("unknown")
    .str.replace(r"[\t\n\r]", " ", regex=True)
    .str.strip()
)
item_out["Publisher"] = (
    item_out["Publisher"]
    .fillna("unknown")
    .str.replace(r"[\t\n\r]", " ", regex=True)
    .str.strip()
)

# Year: coerce to numeric, then drop items with out-of-range years
item_out["Year-Of-Publication"] = pd.to_numeric(
    item_out["Year-Of-Publication"], errors="coerce"
)
valid_year_mask = item_out["Year-Of-Publication"].between(1000, 2005)
n_bad_year = (~valid_year_mask).sum()
item_out = item_out[valid_year_mask].copy()
print(f"  Dropped items with out-of-range year    : {n_bad_year}")

# Drop interactions for the removed items, then drop users left with no ratings
ratings = ratings[ratings["ISBN"].isin(item_out["ISBN"])].copy()
users_with_ratings = ratings["User-ID"].unique()
user_out = user_out[user_out["user_id:token"].isin(users_with_ratings)].copy()
print(f"  Ratings after year-item drop            : {len(ratings):,}")
print(f"  Users  after year-item drop             : {len(user_out):,}")

item_out.columns = [
    "item_id:token", "title:token_seq", "author:token",
    "year:float", "publisher:token"
]

item_path = os.path.join(OUT_DIR, "book-crossing.item")
item_out.to_csv(item_path, sep="\t", index=False)
print(f"  Rows    : {len(item_out):>7,}")
print(f"  Columns : {list(item_out.columns)}")

# Finalise and write inter now that all drops are applied
inter = ratings[["User-ID", "ISBN", "Book-Rating"]].copy()
inter.columns = ["user_id:token", "item_id:token", "rating:float"]
inter_path = os.path.join(OUT_DIR, "book-crossing.inter")
inter.to_csv(inter_path, sep="\t", index=False)
print(f"\n[1b] Finalised book-crossing.inter")
print(f"  Rows    : {len(inter):>7,}")


# Summary
print("Files written to:")
print(f"  {OUT_DIR}")
for fname in ("book-crossing.inter", "book-crossing.user",
              "book-crossing.item", "README.md"):
    fpath = os.path.join(OUT_DIR, fname)
    size_kb = os.path.getsize(fpath) / 1024
    print(f"  {fname:<28}  {size_kb:>8.1f} KB")
