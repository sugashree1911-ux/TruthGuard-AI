import difflib
from flask import Flask, request, jsonify, render_template
import pickle

app = Flask(__name__)

# Load trained machine learning model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# News prediction
@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()
    news = data.get("news", "").strip()

    if not news:
        return jsonify({"error": "Please enter news text"}), 400

    news_vector = vectorizer.transform([news])

    probabilities = model.predict_proba(news_vector)[0]

    confidence = max(probabilities) * 100

    prediction = model.predict(news_vector)[0]

    result = "REAL" if prediction == 1 else "FAKE"
    return jsonify({
        "prediction": result,
        "confidence": round(float(confidence), 2)
    })
@app.route("/compare", methods=["POST"])
def compare():
    data = request.get_json()

    old_news = data.get("old_news", "")
    new_news = data.get("new_news", "")

    if not old_news.strip() or not new_news.strip():
        return jsonify({"error": "Enter both articles"}), 400

    similarity = difflib.SequenceMatcher(
        None, old_news, new_news
    ).ratio() * 100

    old_words = set(old_news.split())
    new_words = set(new_news.split())

    added = " ".join(new_words - old_words)
    removed = " ".join(old_words - new_words)

    return jsonify({
        "similarity": round(similarity, 2),
        "added": added or "No new information",
        "removed": removed or "No information removed"
    })


if __name__ == "__main__":
    app.run(debug=True)