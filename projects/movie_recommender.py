import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Sample dataset of movies and their genres/keywords
movies_data = {
    "title": [
        "The Matrix",
        "Inception",
        "Interstellar",
        "The Dark Knight",
        "Toy Story",
        "Finding Nemo",
        "The Lion King",
        "John Wick",
        "Blade Runner 2049",
    ],
    "description": [
        "sci-fi action virtual reality hackers future artificial intelligence",
        "sci-fi action dreams heist mind thriller",
        "sci-fi space travel black hole drama future",
        "action crime superhero thriller dark city",
        "animation family adventure toys friendship comedy",
        "animation family adventure ocean fish father son",
        "animation family adventure animals kingdom drama",
        "action thriller assassin revenge fast-paced",
        "sci-fi future artificial intelligence detective dystopia",
    ],
}

df = pd.DataFrame(movies_data)

# 2. Convert text descriptions into numerical vectors using TF-IDF
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df["description"])

# 3. Calculate similarity scores between all movies
similarity_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)


# 4. Function to recommend similar movies
def recommend_movies(movie_title, top_n=3):
    if movie_title not in df["title"].values:
        return f"Movie '{movie_title}' not found in database."

    # Find index of the chosen movie
    idx = df[df["title"] == movie_title].index[0]

    # Get similarity scores for all movies compared to the chosen one
    scores = list(enumerate(similarity_matrix[idx]))

    # Sort movies by similarity score (highest first), skipping the movie itself
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[
        1 : top_n + 1
    ]

    recommendations = [df["title"].iloc[i[0]] for i in sorted_scores]
    return recommendations


# 5. Test the recommender system
chosen_movie = "The Matrix"
print(f"If you liked '{chosen_movie}', you might also enjoy:")
for movie in recommend_movies(chosen_movie):
    print(f"- {movie}")
