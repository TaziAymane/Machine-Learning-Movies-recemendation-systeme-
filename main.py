import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np 
import difflib

# ======================
# 1) Charger les données
# ======================
MOVIES_PATH = "./data/dataset.csv"
movies = pd.read_csv(MOVIES_PATH)

# ======================
# 2) Nettoyage / preprocessing
# ======================
movies["genre"] = movies["genre"].fillna("Unknown")
movies["overview"] = movies["overview"].fillna("")

movies["title"] = movies["title"].astype(str).str.strip()
movies["genre"] = movies["genre"].astype(str).str.strip()
movies["overview"] = movies["overview"].astype(str).str.strip()

# (Optionnel) Sauvegarde du dataset nettoyé
# OUTPUT_PATH = "./data/movies_clean.csv"
# movies.to_csv(OUTPUT_PATH, index=False)

# ======================
# 3) Modèle Content-Based
# ======================
movies["combined_text"] = movies["genre"] + " " + movies["overview"]

tfidf = TfidfVectorizer(stop_words="english", max_features=20000)
tfidf_matrix = tfidf.fit_transform(movies["combined_text"])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

# ======================
# 4) Fonction recommandation
# ======================
def recommend_movies(title, top_n=10):
    title = title.strip()

    if title not in indices:
        return f"Film '{title}' introuvable dans le dataset."

    idx = indices[title]

    # 1) Calculer les scores de similarité
    sim_scores = list(enumerate(cosine_sim[idx]))

    # 2) Trier par similarité décroissante
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # 3) Ignorer le premier résultat (le film lui-même)
    sim_scores = sim_scores[1 : top_n + 1]

    # 4) Récupérer les indices recommandés
    movie_indices = [i[0] for i in sim_scores]

    # 5) Retourner les films recommandés
    return movies.loc[movie_indices, ["title", "genre", "vote_average", "vote_count"]]


# ======================
# 5) Test
# ======================
# if __name__ == "__main__":
#     result = recommend_movies("The Godfather", top_n=10)
#     print(result)

# ✅ recommandation avec ranking (à ajouter dans ton fichier)
def recommend_movies_ranked(title, top_n=10, alpha=0.7, beta=0.2, gamma=0.1):
    title = title.strip()
    # Si le titre n'existe pas : chercher le plus proche
    if title not in indices:
        closet = find_close_title(title)
        if closet:
           print(f' ⚠️ Film {title} introuvable . Tu voulais dir : {closet} ?')
           title = closet
        else :
           return f'Film {title} introuvable dans la dataset'
    
    idx=indices[title]

    # Similarités
    sim_socres = list(enumerate(cosine_sim[idx]))
    sim_socres = sorted(sim_socres, key=lambda x: x[1], reverse=True)

    # On prend plus large puis on rerank
    sim_socres = sim_socres[1 : 100] # top 99 proches

    movies_indices = [i[0] for i in sim_socres]
    similarity = [s[1] for s in sim_socres]

    recs = movies.loc[movies_indices, ['title', 'genre', 'vote_average', 'vote_count']].copy()
    recs["similarity"] = similarity 

    # Normalisation vote_average et vote_count
    recs['vote_average_norm'] = (recs['vote_average'] - recs['vote_average'].min()) / (recs['vote_average'].max() - recs['vote_average'].min() + 1e-9)
    recs['vote_count_norm'] = (recs['vote_count'] - recs['vote_count'].min()) / (recs['vote_count'].max() - recs['vote_count'].min() + 1e-9)

    # Score final
    recs['final_score'] = (
        alpha * recs['similarity'] +
        beta * recs['vote_average_norm'] + 
        gamma * recs['vote_count_norm']
    )

    # Trier par score final
    recs = recs.sort_values('final_score' , ascending=False)

    return recs[['title', 'genre', 'similarity', 'vote_average', 'vote_count', 'final_score']].head(top_n)

# if __name__ == '__main__':
#     print(recommend_movies_ranked("The Godfather", top_n=10))

# ✅ Next Step = Recherche tolérante + interface utilisateur (CLI)

# ✅ Fonction pour trouver le titre le plus proche

def find_close_title(title , cutoff=0.6):
    titles = movies['title'].tolist()
    matches = difflib.get_close_matches(title, titles , n=1, cutoff=cutoff)
    return matches[0] if matches else None

# ✅ Étape 5 — Construire une Interface CLI (comme une application)
def run_cli():
    print("\n==============================")
    print("  MOVIE RECOMMENDER SYSTEM")
    print("  (Content-Based + Ranking)")
    print("==============================\n")

    while True:
        user_title = input('Entrez un titre de film (ou "exit" pour quitter) : ').strip()
        if user_title.lower() == 'exit':
            print('Au revoir ! ')
            break

        recs = recommend_movies_ranked(user_title, top_n=10)
        print("\n--- Recommandations ---")
        print(recs)
        print("\n")
    
if __name__ == '__main__':
    run_cli()