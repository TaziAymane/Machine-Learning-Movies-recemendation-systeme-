# 🎬 Movie Recommendation System (Machine Learning)

This project is a **machine learning–based movie recommendation system** built using **content-based filtering** techniques.  
It uses **TF-IDF vectorization** and **cosine similarity** to recommend movies similar to a given title, and then **re-ranks results** using movie ratings and popularity.

The project can be run in two ways:

- ✅ Command Line Interface (CLI)
- ✅ REST API using Flask

---

## 🧠 How the Recommendation Works

### 1. Feature Engineering

Each movie combines its:

- `genre`
- `overview`

into a single text field called:

```
combined_text = genre + overview
```

### 2. Similarity Calculation

- TF-IDF Vectorization
- Cosine Similarity between movies

### 3. Ranking Formula

The final recommendation score is calculated using:

```
final_score =
    0.7 * similarity +
    0.2 * normalized_vote_average +
    0.1 * normalized_vote_count
```

This ensures recommendations are:

- Relevant (content similarity)
- High quality (ratings)
- Popular (vote count)

If the movie title is misspelled or not found, the system automatically tries to find the closest match.

---

## 📂 Dataset

The project expects a CSV dataset with at least the following columns:

- `title`
- `genre`
- `overview`
- `vote_average`
- `vote_count`

📍 Dataset location:

```
./data/dataset.csv
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/movie-recommendation-system.git
cd movie-recommendation-system
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate  # Linux / macOS
venv\Scripts\activate   # Windows
```

### 3. Install requirements

```bash
pip install flask flask-cors pandas numpy scikit-learn
```

---

## ▶️ Run the Project

### 🔹 Option 1: Run in CLI Mode

```bash
python main.py
```

Then type a movie title:

- Type `exit` to quit

---

### 🔹 Option 2: Run as a Flask API

```bash
python app.py
```

Server runs on:

```
http://127.0.0.1:5000/
```

---

## 🌐 API Usage

### Endpoint

```
GET /api/recommend
```

### Query Parameters

| Parameter | Description               | Required             |
| --------- | ------------------------- | -------------------- |
| title     | Movie title               | ✅ Yes               |
| top_n     | Number of recommendations | ❌ No (default = 10) |

### Example

```
http://127.0.0.1:5000/api/recommend?title=Inception&top_n=5
```

### Sample Response

```json
{
  "query": "Inception",
  "results": [
    {
      "title": "Interstellar",
      "genre": "Sci-Fi",
      "similarity": 0.61,
      "vote_average": 8.3,
      "vote_count": 15000,
      "final_score": 0.72
    }
  ]
}
```

---

## 🧪 Error Handling

- Missing title → `400 Bad Request`
- Movie not found → `404 Not Found`
- Dataset missing → runtime error

---

## 🛠 Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- Flask
- Flask-CORS

---

## 🚀 Possible Improvements

- Cache similarity matrix for faster API calls
- Add collaborative filtering
- Docker support
- Frontend UI
- Unit testing

---

## 👤 Author

**Tazi Aymane**  
Machine Learning Student / AI & CyberSecurity
