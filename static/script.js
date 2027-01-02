async function getRecommendations() {

    const user_id = document.getElementById("user_id").value;

    const product_index = document.getElementById("product_index").value;

    const preferences = document.getElementById("preferences").value;

    const resultsDiv = document.getElementById("results");

    if (!user_id) {
        alert("Please enter your User ID.");
        return;
    }

    resultsDiv.innerHTML = "<p>Loading recommendations...</p>";

    try {

        const response = await fetch("/recommend", {
            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                user_id: user_id,
                product_index: Number(product_index),
                preferences: preferences
            })
        });

        const recommendations = await response.json();

        if (!response.ok) {
            throw new Error(recommendations.error || "Something went wrong.");
        }

        resultsDiv.innerHTML = "<h2>Recommended Products</h2>";

        recommendations.forEach(product => {

            resultsDiv.innerHTML += `
                <div class="product-card">

                    <h3>${product.title}</h3>

                    <p>
                        <strong>Hybrid Score:</strong>
                        ${product.hybrid_score.toFixed(3)}
                    </p>

                    <p>
                        <strong>Why recommended:</strong>
                        ${product.explanation}
                    </p>

                </div>
            `;

        });

        if (recommendations.length === 0) {
            resultsDiv.innerHTML = "<p>No recommendations found.</p>";
        }

    } catch (error) {

        resultsDiv.innerHTML = `<p>Error: ${error.message}</p>`;

    }
}