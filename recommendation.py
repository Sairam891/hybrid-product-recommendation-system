import os
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

os.makedirs("models", exist_ok=True)

embedding_path = "models/product_embeddings.npy"

# 1. Load preprocessed dataset
df = pd.read_csv("data/amazon_electronics.csv")

# Keep unique products
products = df.drop_duplicates(
    subset=["parent_asin"]
).head(15000).copy()

products.reset_index(drop=True, inplace=True)

# 2. Load BERT model
print("Loading BERT model...")

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased")

model.eval()

# 3. Generate BERT embeddings

def get_embeddings(texts, batch_size=16):

    embeddings = []

    for i in range(0, len(texts), batch_size):

        batch_texts = texts[i:i + batch_size]

        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)

        # Mean pooling with attention mask
        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"].unsqueeze(-1)

        masked_embeddings = token_embeddings * attention_mask

        embedding = masked_embeddings.sum(dim=1) / attention_mask.sum(dim=1)

        embeddings.extend(embedding.numpy())

        print(f"Processed {min(i + batch_size, len(texts))}/{len(texts)} products")

    return np.array(embeddings)



if os.path.exists(embedding_path):

    print("Loading saved embeddings...")

    product_embeddings = np.load(embedding_path)

else:

    print("Generating product embeddings...")

    product_embeddings = get_embeddings(
        products["product_text"].fillna("").tolist()
    )

    np.save(embedding_path, product_embeddings)

    print("Embeddings saved successfully!")

# 4. Calculate product similarity
similarity_matrix = cosine_similarity(product_embeddings)

print("BERT recommendations ready!")


# 5. Recommend similar products
def recommend_products(product_index, top_n=5):

    scores = similarity_matrix[product_index]

    similar_indices = scores.argsort()[::-1][1:top_n + 1]

    recommendations = products.iloc[similar_indices][
        ["parent_asin", "title"]
    ].copy()

    recommendations["similarity_score"] = scores[similar_indices]

    return recommendations


# Test recommendation
print("\nSample recommendations:")

print(recommend_products(0))
