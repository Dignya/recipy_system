import pandas as pd
from flask import Flask, request, render_template, session, redirect, url_for
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

app = Flask(__name__)
app.secret_key = "your_secret_key"  # Needed for session

# Load dataset
df = pd.read_csv("recipes.csv", encoding='latin1')
df["Ingredients"] = df["Ingredients"].fillna("").str.lower()
df["Instructions"] = df["Instructions"].fillna("No instructions available.")
df["Difficulty"] = df["Difficulty"].fillna("Unknown")
df["Quantity per Serving"] = df["Quantity per Serving"].fillna("")

vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
tfidf_matrix = vectorizer.fit_transform(df["Ingredients"])

# Quantity adjustment function
def adjust_quantities(recipe_row, servings):
    ingredients_with_qty = recipe_row["Quantity per Serving"].split(", ")
    adjusted_ingredients = []
    for item in ingredients_with_qty:
        try:
            ingredient, qty = item.rsplit("-", 1)
            qty_value = float(qty[:-2])
            unit = qty[-2:]
            adjusted_qty = qty_value * servings
            adjusted_ingredients.append(f"{ingredient} - {adjusted_qty}{unit}")
        except:
            adjusted_ingredients.append(item)
    return ", ".join(adjusted_ingredients)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        user_ingredients = request.form["ingredients"].lower().split(", ")
        servings = int(request.form["servings"])

        user_vector = vectorizer.transform([" ".join(user_ingredients)])
        similarity_scores = cosine_similarity(user_vector, tfidf_matrix).flatten()
        top_indices = similarity_scores.argsort()[-5:][::-1]

        suggestions = df.iloc[top_indices].copy()
        suggestions["Adjusted Ingredients"] = suggestions.apply(
            lambda row: adjust_quantities(row, servings), axis=1
        )

        recipe_results = suggestions[["Recipe Name", "Ingredients", "Quantity per Serving", 
                                      "Instructions", "Time (mins)", "Difficulty", "Adjusted Ingredients"]]

        session["recommended_recipes"] = list(recipe_results["Recipe Name"])
        session["servings"] = servings

        return render_template("results.html", recipes=recipe_results.to_dict(orient="records"), servings=servings)

    return render_template("index.html")

@app.route("/evaluate", methods=["POST"])
def evaluate():
    recommended = session.get("recommended_recipes", [])
    relevant = request.form.getlist("relevant")

    # Binary relevance list
    y_true = [1 if recipe in relevant else 0 for recipe in recommended]

    precision = round(sum(y_true) / len(y_true), 2)
    recall = round(sum(y_true) / len(relevant), 2) if relevant else 0
    f1 = round(2 * (precision * recall) / (precision + recall), 2) if (precision + recall) else 0

    # Mean Reciprocal Rank
    def mean_reciprocal_rank(relevance_list):
        for idx, val in enumerate(relevance_list):
            if val == 1:
                return round(1 / (idx + 1), 2)
        return 0.0

    mrr = mean_reciprocal_rank(y_true)

    return render_template("metrics.html", precision=precision, recall=recall, f1=f1, mrr=mrr)

if __name__ == "__main__":
    app.run(debug=True)
