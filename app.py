from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from main import recommend_movies_ranked

app = Flask(__name__)
CORS(app)

# FRONTEND
@app.get("/")
def home():
    return render_template("index.html")

# API
@app.get("/api/recommend")
def recommend():
    title = (request.args.get("title") or "").strip()
    top_n = int(request.args.get("top_n") or 10)

    if not title:
        return jsonify({"error": "Missing title"}), 400

    recs = recommend_movies_ranked(title, top_n=top_n)

    if isinstance(recs, str):
        return jsonify({"error": recs}), 404

    return jsonify({
        "query": title,
        "results": recs.to_dict(orient="records")
    })

if __name__ == "__main__":
    app.run(debug=True)
