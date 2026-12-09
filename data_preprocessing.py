
import pandas as pd
import json
import gzip
import os

# Dataset paths
reviews_path = "data/Electronics.jsonl"
metadata_path = "data/meta_Electronics.jsonl"

# Support both JSONL and compressed JSONL files
def open_file(path):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


# 1. Load 30,000 reviews
reviews_list = []

print("Loading reviews...")

with open_file(reviews_path) as file:
    for i, line in enumerate(file):
        if i >= 30000:
            break

        reviews_list.append(json.loads(line))

reviews = pd.DataFrame(reviews_list)

print("Reviews loaded:", len(reviews))


# 2. Select required review columns
reviews = reviews[
    ["user_id", "parent_asin", "rating", "title", "text"]
].copy()

reviews.rename(columns={
    "title": "review_title",
    "text": "review_text"
}, inplace=True)

reviews.dropna(
    subset=["user_id", "parent_asin", "rating"],
    inplace=True
)

reviews["rating"] = pd.to_numeric(
    reviews["rating"], errors="coerce"
)

reviews.dropna(subset=["rating"], inplace=True)

product_ids = set(reviews["parent_asin"])


# 3. Load matching product metadata
metadata_list = []

print("Loading product metadata...")

with open_file(metadata_path) as file:
    for line in file:
        item = json.loads(line)

        if item.get("parent_asin") in product_ids:
            metadata_list.append(item)

metadata = pd.DataFrame(metadata_list)

print("Matching products found:", len(metadata))


# 4. Select product information
metadata = metadata[
    ["parent_asin", "title", "description",
     "features", "main_category"]
].copy()

# Convert lists into text
for col in ["description", "features"]:
    metadata[col] = metadata[col].apply(
        lambda x: " ".join(map(str, x))
        if isinstance(x, list)
        else str(x) if pd.notna(x) else ""
    )

# Remove duplicate products
metadata.drop_duplicates(
    subset=["parent_asin"],
    inplace=True
)


# 5. Merge reviews and metadata
df = pd.merge(
    reviews,
    metadata,
    on="parent_asin",
    how="inner"
)

print("Combined dataset:", df.shape)


# 6. Clean the combined dataset
df.drop_duplicates(
    subset=["user_id", "parent_asin"],
    keep="last",
    inplace=True
)

df["review_text"] = df["review_text"].fillna("")
df["review_title"] = df["review_title"].fillna("")
df["title"] = df["title"].fillna("Unknown Product")
df["description"] = df["description"].fillna("")
df["features"] = df["features"].fillna("")
df["main_category"] = df["main_category"].fillna("Unknown")


# 7. Create product text for BERT
df["product_text"] = (
    df["title"] + " " +
    df["description"] + " " +
    df["features"]
)


# 8. Save final dataset
output_path = "data/amazon_electronics.csv"

df.to_csv(output_path, index=False)

print("\nPreprocessing completed!")
print("Final dataset shape:", df.shape)
print("Saved to:", output_path)

print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())
