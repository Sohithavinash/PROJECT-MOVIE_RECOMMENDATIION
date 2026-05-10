"""
mrs_ensemble_learning.py
Core Ensemble Recommendation Engine
Algorithms: TF-IDF, BM25, Jaccard, LSI (Latent Semantic Indexing), Word2Vec
Ensemble: Majority Voting
"""

import os
import ast
import pickle
import warnings
import numpy as np
import pandas as pd
from collections import Counter

# NLP / ML
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import issparse
from rank_bm25 import BM25Okapi
from gensim import corpora, models, similarities
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

warnings.filterwarnings("ignore")

# Download NLTK data (one-time)
for pkg in ['stopwords', 'punkt']:
    try:
        nltk.data.find(f'tokenizers/{pkg}' if pkg == 'punkt' else f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words('english'))
MODEL_PATH = "models/recommendation_model.pkl"


# ══════════════════════════════════════════════
# 1. DATA LOADING & FEATURE ENGINEERING
# ══════════════════════════════════════════════
def load_and_prepare_data(movies_path="dataset/tmdb_5000_movies.csv",
                           credits_path="dataset/tmdb_5000_credits.csv"):
    """
    Load TMDB dataset, merge movies + credits, and build a combined
    content 'soup' for each movie (genres, keywords, cast, crew, overview).
    """
    movies  = pd.read_csv(movies_path)
    credits = pd.read_csv(credits_path)

    # Rename for merge
    if 'movie_id' in credits.columns:
        credits = credits.rename(columns={'movie_id': 'id'})
    elif 'title' in credits.columns and 'id' not in credits.columns:
        credits = credits.rename(columns={'title': 'credit_title'})

    df = movies.merge(credits, on='id', how='left')

    # Parse JSON-like string columns
    def parse_list(val, key='name', top_n=None):
        try:
            items = ast.literal_eval(val)
            names = [item[key] for item in items]
            return names[:top_n] if top_n else names
        except Exception:
            return []

    def get_director(crew_val):
        try:
            crew = ast.literal_eval(crew_val)
            for member in crew:
                if member.get('job') == 'Director':
                    return [member.get('name', '')]
            return []
        except Exception:
            return []

    df['genres']    = df['genres'].apply(lambda x: parse_list(x))
    df['keywords']  = df['keywords'].apply(lambda x: parse_list(x))
    df['cast']      = df['cast'].apply(lambda x: parse_list(x, top_n=3))
    df['crew']      = df['crew'].apply(lambda x: get_director(x))
    df['overview']  = df['overview'].fillna('')

    # Clean: remove spaces inside names so "Samuel L Jackson" → "SamuelLJackson"
    def clean_names(lst):
        return [name.replace(" ", "").lower() for name in lst]

    df['genres']   = df['genres'].apply(clean_names)
    df['keywords'] = df['keywords'].apply(clean_names)
    df['cast']     = df['cast'].apply(clean_names)
    df['crew']     = df['crew'].apply(clean_names)

    # Build 'soup' — combined text for each movie
    def build_soup(row):
        genres   = " ".join(row['genres'])
        keywords = " ".join(row['keywords'])
        cast     = " ".join(row['cast'])
        crew     = " ".join(row['crew'])
        overview = " ".join([
            w.lower() for w in row['overview'].split()
            if w.lower() not in STOP_WORDS and len(w) > 2
        ])
        return f"{genres} {keywords} {cast} {crew} {overview}"

    df['soup'] = df.apply(build_soup, axis=1)
    df = df[['id', 'title_x', 'soup', 'vote_average', 'popularity']].copy()
    df = df.rename(columns={'title_x': 'title'})
    df = df.dropna(subset=['title', 'soup'])
    df = df.drop_duplicates(subset='title')
    df = df.reset_index(drop=True)

    print(f"Dataset prepared: {len(df)} movies")
    return df


# ══════════════════════════════════════════════
# 2. ALGORITHM IMPLEMENTATIONS
# ══════════════════════════════════════════════

# ── 2a. TF-IDF + Cosine Similarity ──────────
def build_tfidf(df):
    tfidf = TfidfVectorizer(stop_words='english', max_features=10000, ngram_range=(1, 2))
    matrix = tfidf.fit_transform(df['soup'])
    return tfidf, matrix


def tfidf_recommend(title, df, tfidf_matrix, top_n=10):
    idx = df.index[df['title'].str.lower() == title.lower()].tolist()
    if not idx:
        return []
    sim = cosine_similarity(tfidf_matrix[idx[0]], tfidf_matrix).flatten()
    sim[idx[0]] = 0
    top_idx = sim.argsort()[::-1][:top_n]
    return df['title'].iloc[top_idx].tolist()


# ── 2b. BM25 ────────────────────────────────
def build_bm25(df):
    tokenized = [doc.split() for doc in df['soup']]
    return BM25Okapi(tokenized)


def bm25_recommend(title, df, bm25_model, top_n=10):
    idx = df.index[df['title'].str.lower() == title.lower()].tolist()
    if not idx:
        return []
    query   = df['soup'].iloc[idx[0]].split()
    scores  = bm25_model.get_scores(query)
    scores[idx[0]] = 0
    top_idx = np.argsort(scores)[::-1][:top_n]
    return df['title'].iloc[top_idx].tolist()


# ── 2c. Jaccard Similarity ──────────────────
def jaccard_score(set_a, set_b):
    a, b = set(set_a), set(set_b)
    if not a | b:
        return 0
    return len(a & b) / len(a | b)


def jaccard_recommend(title, df, top_n=10):
    idx = df.index[df['title'].str.lower() == title.lower()].tolist()
    if not idx:
        return []
    query_tokens = set(df['soup'].iloc[idx[0]].split())
    scores = []
    for i, row in df.iterrows():
        if i == idx[0]:
            scores.append(0)
        else:
            doc_tokens = set(row['soup'].split())
            scores.append(jaccard_score(query_tokens, doc_tokens))
    top_idx = np.argsort(scores)[::-1][:top_n]
    return df['title'].iloc[top_idx].tolist()


# ── 2d. LSI (Latent Semantic Indexing) ──────
def build_lsi(df, num_topics=150):
    texts      = [simple_preprocess(doc) for doc in df['soup']]
    dictionary = corpora.Dictionary(texts)
    corpus     = [dictionary.doc2bow(text) for text in texts]
    tfidf_m    = models.TfidfModel(corpus)
    corpus_tfidf = tfidf_m[corpus]
    lsi_model  = models.LsiModel(corpus_tfidf, id2word=dictionary, num_topics=num_topics)
    index      = similarities.MatrixSimilarity(lsi_model[corpus_tfidf])
    return dictionary, tfidf_m, lsi_model, index


def lsi_recommend(title, df, dictionary, tfidf_m, lsi_model, index, top_n=10):
    idx = df.index[df['title'].str.lower() == title.lower()].tolist()
    if not idx:
        return []
    query  = simple_preprocess(df['soup'].iloc[idx[0]])
    vec    = dictionary.doc2bow(query)
    vec_tfidf = tfidf_m[vec]
    vec_lsi   = lsi_model[vec_tfidf]
    sims      = index[vec_lsi]
    sims      = list(enumerate(sims))
    sims[idx[0]] = (idx[0], 0)
    sims_sorted  = sorted(sims, key=lambda x: x[1], reverse=True)[:top_n]
    return [df['title'].iloc[i] for i, _ in sims_sorted]


# ── 2e. Word2Vec ─────────────────────────────
def build_word2vec(df, vector_size=100, window=5, min_count=2, epochs=10):
    sentences = [simple_preprocess(doc) for doc in df['soup']]
    w2v_model = Word2Vec(sentences, vector_size=vector_size, window=window,
                          min_count=min_count, workers=4, epochs=epochs, seed=42)
    # Build document vectors
    def doc_vector(tokens):
        vecs = [w2v_model.wv[w] for w in tokens if w in w2v_model.wv]
        return np.mean(vecs, axis=0) if vecs else np.zeros(vector_size)

    doc_vectors = np.array([
        doc_vector(simple_preprocess(doc)) for doc in df['soup']
    ])
    return w2v_model, doc_vectors


def w2v_recommend(title, df, w2v_model, doc_vectors, top_n=10):
    idx = df.index[df['title'].str.lower() == title.lower()].tolist()
    if not idx:
        return []
    query_vec = doc_vectors[idx[0]].reshape(1, -1)
    sims = cosine_similarity(query_vec, doc_vectors).flatten()
    sims[idx[0]] = 0
    top_idx = np.argsort(sims)[::-1][:top_n]
    return df['title'].iloc[top_idx].tolist()


# ══════════════════════════════════════════════
# 3. ENSEMBLE — MAJORITY VOTING
# ══════════════════════════════════════════════
def ensemble_recommend(title, df, models_dict, top_n=5):
    """
    Combine recommendations from all algorithms via majority voting.
    Each algorithm votes for its top-N movies;
    final recommendation = movies with most votes.
    """
    all_recommendations = []

    try:
        recs = tfidf_recommend(title, df, models_dict['tfidf_matrix'], top_n=top_n * 2)
        all_recommendations.extend(recs)
    except Exception:
        pass

    try:
        recs = bm25_recommend(title, df, models_dict['bm25'], top_n=top_n * 2)
        all_recommendations.extend(recs)
    except Exception:
        pass

    try:
        recs = jaccard_recommend(title, df, top_n=top_n * 2)
        all_recommendations.extend(recs)
    except Exception:
        pass

    try:
        recs = lsi_recommend(
            title, df,
            models_dict['lsi_dict'],
            models_dict['lsi_tfidf'],
            models_dict['lsi_model'],
            models_dict['lsi_index'],
            top_n=top_n * 2
        )
        all_recommendations.extend(recs)
    except Exception:
        pass

    try:
        recs = w2v_recommend(title, df, models_dict['w2v_model'],
                              models_dict['doc_vectors'], top_n=top_n * 2)
        all_recommendations.extend(recs)
    except Exception:
        pass

    if not all_recommendations:
        return []

    # Remove the query movie from results
    all_recommendations = [r for r in all_recommendations
                           if r.lower() != title.lower()]

    # Majority voting
    vote_counts = Counter(all_recommendations)
    top_voted   = [movie for movie, _ in vote_counts.most_common(top_n)]
    return top_voted


# ══════════════════════════════════════════════
# 4. TMDB POSTER FETCHING
# ══════════════════════════════════════════════
TMDB_API_KEY = "8265bd1679663a7ea12ac168da84d2e8"  # public demo key

def fetch_poster(movie_title):
    """Fetch movie poster URL from TMDB API."""
    try:
        import requests
        url     = "https://api.themoviedb.org/3/search/movie"
        params  = {"api_key": TMDB_API_KEY, "query": movie_title}
        resp    = requests.get(url, params=params, timeout=5)
        data    = resp.json()
        results = data.get("results", [])
        if results and results[0].get("poster_path"):
            return f"https://image.tmdb.org/t/p/w500{results[0]['poster_path']}"
    except Exception:
        pass
    return "https://via.placeholder.com/200x300?text=No+Poster"


# ══════════════════════════════════════════════
# 5. LOAD / SAVE MODELS
# ══════════════════════════════════════════════
def save_models(df, models_dict, path=MODEL_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump({'df': df, 'models': models_dict}, f)
    print(f"[✓] Models saved to {path}")


def load_models(path=MODEL_PATH):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    print(f"[✓] Models loaded from {path}")
    return data['df'], data['models']


# ══════════════════════════════════════════════
# 6. MAIN — build and save all models
# ══════════════════════════════════════════════
def build_all_models(movies_path="dataset/tmdb_5000_movies.csv",
                     credits_path="dataset/tmdb_5000_credits.csv"):
    print("Building all recommendation models...")
    df = load_and_prepare_data(movies_path, credits_path)

    print("[1] Building TF-IDF...")
    tfidf_vec, tfidf_mat = build_tfidf(df)

    print("[2] Building BM25...")
    bm25 = build_bm25(df)

    print("[3] Building LSI...")
    lsi_dict, lsi_tfidf, lsi_model, lsi_index = build_lsi(df)

    print("[4] Building Word2Vec...")
    w2v_model, doc_vecs = build_word2vec(df)

    models_dict = {
        'tfidf_vec':    tfidf_vec,
        'tfidf_matrix': tfidf_mat,
        'bm25':         bm25,
        'lsi_dict':     lsi_dict,
        'lsi_tfidf':    lsi_tfidf,
        'lsi_model':    lsi_model,
        'lsi_index':    lsi_index,
        'w2v_model':    w2v_model,
        'doc_vectors':  doc_vecs,
    }

    save_models(df, models_dict)
    print("\nAll models built successfully!")
    return df, models_dict


if __name__ == "__main__":
    build_all_models()
