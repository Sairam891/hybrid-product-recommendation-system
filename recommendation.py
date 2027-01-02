import os
import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=api_key)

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


# Collaborative Filtering

print("\nBuilding user-item rating matrix...")

# Keep all ratings for the selected 15,000 products
ratings = df[
    df["parent_asin"].isin(products["parent_asin"])
].copy()

# Create user and product mappings
user_ids = ratings["user_id"].unique()
product_ids = products["parent_asin"].tolist()

user_to_index = {
    user: i for i, user in enumerate(user_ids)
}

product_to_index = {
    product: i for i, product in enumerate(product_ids)
}

# Convert IDs into numerical indices
user_indices = ratings["user_id"].map(user_to_index)
product_indices = ratings["parent_asin"].map(product_to_index)

# Create sparse user-item rating matrix
rating_matrix = csr_matrix(
    (
        ratings["rating"].astype(float),
        (user_indices, product_indices)
    ),
    shape=(len(user_ids), len(product_ids))
)

print("User-item rating matrix created!")

# Calculate sparse user similarities
print("Calculating user similarities...")

user_similarity = cosine_similarity(
    rating_matrix,
    dense_output=False
)

# Remove self-similarity
user_similarity.setdiag(0)
user_similarity.eliminate_zeros()

print("Collaborative Filtering is ready!")


# Recommend products using CF
def recommend_by_cf(user_id, top_n=5):

    if user_id not in user_to_index:
        return pd.DataFrame()

    user_index = user_to_index[user_id]

    # Get similar users
    similar_users = user_similarity[user_index]

    # Calculate recommendation scores
    scores = similar_users @ rating_matrix

    scores = scores.toarray().flatten()

    # Exclude products already rated by the user
    rated_products = rating_matrix[
        user_index
    ].toarray().flatten()

    scores[rated_products > 0] = -1

    # Get products with positive scores
    valid_indices = np.where(scores > 0)[0]

    top_indices = valid_indices[
        np.argsort(scores[valid_indices])[::-1][:top_n]
    ]

    recommendations = products.iloc[top_indices][
        ["parent_asin", "title"]
    ].copy()

    recommendations["cf_score"] = scores[top_indices]

    return recommendations


# Hybrid Recommendation

def recommend_hybrid(user_id, product_index, top_n=5):

    # Get BERT similarity scores
    bert_scores = similarity_matrix[product_index].copy()

    # Get CF scores
    cf_recommendations = recommend_by_cf(
        user_id,
        top_n=len(products)
    )

    # Create a score array for all products
    cf_scores = np.zeros(len(products))

    if not cf_recommendations.empty:

        for _, row in cf_recommendations.iterrows():

            product_id = row["parent_asin"]

            product_index_cf = product_to_index[product_id]

            cf_scores[product_index_cf] = row["cf_score"]

    # Normalize BERT scores
    bert_min = bert_scores.min()
    bert_max = bert_scores.max()

    if bert_max > bert_min:
        bert_scores = (
            (bert_scores - bert_min) /
            (bert_max - bert_min)
        )

    # Normalize CF scores
    cf_max = cf_scores.max()

    if cf_max > 0:
        cf_scores = cf_scores / cf_max

    # Combine both scores
    hybrid_scores = (
        0.6 * bert_scores +
        0.4 * cf_scores
    )

    # Exclude the input product itself
    hybrid_scores[product_index] = -1

    # Get top recommendations
    top_indices = hybrid_scores.argsort()[::-1][:top_n]

    recommendations = products.iloc[top_indices][
        ["parent_asin", "title"]
    ].copy()

    recommendations["hybrid_score"] = hybrid_scores[top_indices]

    return recommendations


# Gemini API - Product Explanations

def generate_explanation(product_title, user_preferences):

    prompt = f"""
    You are a product recommendation assistant.

    A user is interested in: {user_preferences}

    Recommended product: {product_title}

    Explain in 2-3 simple sentences why this product
    might be relevant to the user's interests.

    Do not invent product specifications.
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


print("\nTesting Gemini API:")

explanation = generate_explanation(
    "Wireless Bluetooth Headphones",
    "Electronics and audio products"
)

print(explanation)



def explain_recommendations(recommendations, user_preferences):
    recommendations = recommendations.copy()

    explanations = []

    for _, row in recommendations.iterrows():
        explanation = generate_explanation(
            row["title"],
            user_preferences
        )

        explanations.append(explanation)

    recommendations["explanation"] = explanations

    return recommendations



print("\nTesting Hybrid Recommendations with Gemini:")

sample_user = ratings["user_id"].iloc[0]

hybrid_results = recommend_hybrid(
    sample_user,
    product_index=0,
    top_n=3
)

final_results = explain_recommendations(
    hybrid_results,
    "Electronics and audio products"
)

print(final_results[["title", "hybrid_score", "explanation"]])
