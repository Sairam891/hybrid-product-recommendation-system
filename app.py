
from flask import Flask, render_template, request, jsonify

from recommendation import (
    recommend_hybrid,
    explain_recommendations,
    ratings
)

app = Flask(__name__)


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Get product recommendations
@app.route("/recommend", methods=["POST"])
def recommend():

    data = request.get_json()

    user_id = data.get("user_id")
    product_index = int(data.get("product_index", 0))
    user_preferences = data.get(
        "preferences",
        "Electronics"
    )

    recommendations = recommend_hybrid(
        user_id,
        product_index,
        top_n=3
    )

    recommendations = explain_recommendations(
        recommendations,
        user_preferences
    )

    results = recommendations.to_dict(
        orient="records"
    )

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True)