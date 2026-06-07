# codsoft-task-1
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample Dataset: Movies and their plot summaries
data = {
    'Movie_Title': [
        'The Dark Knight', 'Inception', 'Interstellar', 
        'Toy Story', 'Finding Nemo', 'The Matrix'
    ],
    'Description': [
        'A gritty comic book movie about Batman fighting crime and a chaotic Joker in Gotham.',
        'A thief steals corporate secrets through the use of dream-sharing technology in sci-fi heist.',
        'A team of explorers travel through a wormhole in space in an epic sci-fi journey to save humanity.',
        'A cowboy doll and an astronaut figure come to life and embark on an animated adventure.',
        'An adventurous clownfish searches for his lost son in the vast animated ocean landscape.',
        'A computer hacker learns from mysterious rebels about the true nature of his reality and his role in a sci-fi war.'
    ]
}

df = pd.DataFrame(data)

# Step 1: Convert text descriptions into numerical vectors using TF-IDF
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['Description'])

# Step 2: Compute the Cosine Similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Step 3: Recommendation Function
def get_recommendations(title, cosine_sim_matrix=cosine_sim):
    # Find index of the movie that matches the title
    try:
        idx = df[df['Movie_Title'] == title].index[0]
    except IndexError:
        return f"Movie '{title}' not found in database."

    # Get pairwise similarity scores of all movies with that movie
    sim_scores = list(enumerate(cosine_sim_matrix[idx]))

    # Sort the movies based on similarity scores (highest first)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get the score of the most similar movie (excluding itself)
    most_similar_idx = sim_scores[1][0]
    similarity_score = sim_scores[1][1]

    return df['Movie_Title'].iloc[most_similar_idx], similarity_score

# Test the recommendation system
target_movie = 'Inception'
recommended, score = get_recommendations(target_movie)

print(f"Because you watched: '{target_movie}'")
print(f"We recommend: '{recommended}' (Similarity Score: {score:.2f})")p