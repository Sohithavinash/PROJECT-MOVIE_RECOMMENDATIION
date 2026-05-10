"""
train.py - Build and save all ensemble models
Run this first before starting app.py
"""
import os
import sys

MOVIES_PATH  = "dataset/tmdb_5000_movies.csv"
CREDITS_PATH = "dataset/tmdb_5000_credits.csv"

if not os.path.exists(MOVIES_PATH) or not os.path.exists(CREDITS_PATH):
    print("=" * 60)
    print("DATASET NOT FOUND")
    print("=" * 60)
    print(f"\nPlease download the TMDB 5000 Movie Dataset from:")
    print("  https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
    print(f"\nPlace these files in the dataset/ folder:")
    print(f"  dataset/tmdb_5000_movies.csv")
    print(f"  dataset/tmdb_5000_credits.csv")
    sys.exit(1)

from mrs_ensemble_learning import build_all_models

print("=" * 60)
print("MOVIE RECOMMENDATION SYSTEM — MODEL TRAINING")
print("=" * 60)

df, models_dict = build_all_models(MOVIES_PATH, CREDITS_PATH)

print("\nSample recommendation test:")
test_titles = ["The Dark Knight", "Avatar", "Inception"]
for title in test_titles:
    recs = []
    from mrs_ensemble_learning import ensemble_recommend
    recs = ensemble_recommend(title, df, models_dict, top_n=5)
    print(f"\n  '{title}' → {recs}")

print("\n" + "=" * 60)
print("Training complete! Run 'python app.py' to start the web app.")
print("=" * 60)
