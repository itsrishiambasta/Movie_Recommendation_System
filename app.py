import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random
import requests
import re

# Initialize recommend click flag in session state
if 'recommend_clicked' not in st.session_state:
    st.session_state.recommend_clicked = False

# Set page layout and title
st.set_page_config(page_title="Movie Recommender", layout="wide")

# Apply custom dark theme styling
st.markdown("""
    <style>
        body {
            background-color: #0e1117;
            color: white;
        }
        .css-18e3th9 {
            background-color: #0e1117;
        }
        .stButton>button {
            background-color: #6c63ff;
            color: white;
            padding: 8px 20px;
            border-radius: 8px;
            font-weight: bold;
        }
        .stTextInput>div>div>input, .stSelectbox>div>div>div {
            background-color: #1e1e1e;
            color: white;
        }
        .block-container {
            padding-top: 1rem;
        }
        h1 {
            font-size: 3rem;
            font-weight: bold;
            text-align: center;
        }
    </style>
""", unsafe_allow_html=True)

# App main heading
st.markdown("<h1>🎬 Movie Recommendation System</h1>", unsafe_allow_html=True)

# Load movie data (only id and title)
movies = pd.read_csv("F:/NIMT/movie_recommender/ml-100k/u.item", sep='|', encoding='latin-1', header=None)
movies = movies[[0, 1]]
movies.columns = ['movie_id', 'title']

# Generate dummy genres
genres = ['Action', 'Comedy', 'Drama', 'Thriller', 'Romance', 'Sci-Fi', 'Horror', 'Adventure']
movies['genres'] = [', '.join(random.sample(genres, 3)) for _ in range(len(movies))]

# Create genre similarity matrix using CountVectorizer
vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(movies['genres'])
similarity = cosine_similarity(genre_matrix)

# Genre-based recommendation function
def recommend(movie_title):
    if movie_title not in movies['title'].values:
        return ["Movie not found."]
    idx = movies[movies['title'] == movie_title].index[0]
    sim_scores = sorted(list(enumerate(similarity[idx])), key=lambda x: x[1], reverse=True)[1:6]
    return [movies.iloc[i[0]]['title'] for i in sim_scores]

# Load TMDB dataset for plot-based recommendation
plot_df = pd.read_csv("F:/NIMT/movie_recommender/archive (2)/tmdb_5000_movies.csv", low_memory=False)
plot_df = plot_df[['title', 'overview']].dropna().iloc[:3000]
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(plot_df['overview'])
tfidf_similarity = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Plot-based recommendation function
def recommend_by_plot(movie_title):
    movie_title = movie_title.lower().strip()
    titles = plot_df['title'].str.lower().tolist()
    if movie_title not in titles:
        return ["Movie not found in plot-based dataset."]
    idx = titles.index(movie_title)
    sim_scores = sorted(list(enumerate(tfidf_similarity[idx])), key=lambda x: x[1], reverse=True)[1:6]
    return [plot_df.iloc[i[0]]['title'] for i in sim_scores]

# Poster fetch using OMDB API
OMDB_API_KEY = '80c4149d'

def clean_title(title):
    return re.sub(r"\(.*?\)", "", title).strip()

def fetch_poster(movie_name):
    try:
        name = clean_title(movie_name)
        url = f"http://www.omdbapi.com/?apikey={OMDB_API_KEY}&t={name}"
        data = requests.get(url, timeout=5).json()
        if data.get("Poster") and data["Poster"] != "N/A":
            return data["Poster"]
    except:
        pass
    return "https://via.placeholder.com/300x450.png?text=No+Poster+Found"

# Sidebar genre filter
st.sidebar.title("🎬 Filter by Genre")
all_genres = genres + ['Animation', 'Fantasy']
selected_genres = st.sidebar.multiselect("Choose genres:", all_genres, default=[])
filtered_movies = movies if not selected_genres else movies[movies['genres'].apply(lambda g: any(genre in g for genre in selected_genres))]

# Recommendation method and input
option = st.selectbox("Choose recommendation type:", ["Genre-based (by genres)", "Plot-based (by overview)"])
if option.startswith("Genre"):
    selected_movie = st.selectbox("Select a movie", filtered_movies['title'].values)
else:
    selected_movie = st.text_input("Enter movie title (e.g., Avatar, The Matrix)")

# Only Recommend button (Clear removed)
col1 = st.columns(1)[0]
with col1:
    if st.button("🎬 Recommend", use_container_width=True):
        st.session_state.recommend_clicked = True

# Display recommendations if triggered
if st.session_state.recommend_clicked and selected_movie:
    with st.spinner("Fetching recommendations..."):
        recommendations = recommend(selected_movie) if option.startswith("Genre") else recommend_by_plot(selected_movie)
        st.subheader("🎥 Recommended Movies")

        html = ""
        for movie in recommendations:
            poster_url = fetch_poster(movie)
            html += (
                f"<div style='display:inline-block; margin-right:15px; text-align:center;'>"
                f"<img src='{poster_url}' style='height:200px; border-radius:10px;' alt={movie}><br>"
                f"<p style='color:white; font-size:14px;'>{movie}</p>"
                f"</div>"
            )

        st.markdown(
            f"<div style='white-space: nowrap; overflow-x: auto;'>{html}</div>",
            unsafe_allow_html=True
        )