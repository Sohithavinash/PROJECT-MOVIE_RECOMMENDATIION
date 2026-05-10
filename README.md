# Movie Recommendation System using Ensemble Learning

## Project Overview
An ensemble learning-based movie recommendation system that combines multiple algorithms — **TF-IDF, BM25, LSI, Word2Vec, Jaccard Similarity** — using majority voting to produce superior recommendations.

**Team:** Dhanush Dharam, Sohith Avinash Gangireddy, Revanth Kaki, Hemish Yallaga  
**Guide:** Dr. Riju Bhattacharya | GITAM School of Technology, Visakhapatnam, 2025

## Project Structure
```
Project3_Movie_Recommendation/
├── dataset/
│   └── tmdb_5000_movies.csv        # Download from Kaggle (see below)
│   └── tmdb_5000_credits.csv       # Download from Kaggle (see below)
├── templates/
│   └── index.html                  # Frontend UI
├── static/css/
│   └── style.css
├── models/                         # Auto-generated after training
│   └── recommendation_model.pkl
├── mrs_ensemble_learning.py        # Core ML algorithms
├── train.py                        # Training / model generation
├── app.py                          # Flask web application
├── requirements.txt
└── README.md
```

## Dataset
**Dataset:** TMDB 5000 Movies Dataset  
**Source:** https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

**To download:**
1. Go to the Kaggle link above
2. Download both `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`
3. Place them inside the `dataset/` folder

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Train Model (generates recommendation_model.pkl)
```bash
python train.py
```

### Step 2: Run Web App
```bash
python app.py
```
Open http://127.0.0.1:5000 in your browser.

## Algorithms Used
| Algorithm | Type | Strength |
|-----------|------|---------|
| TF-IDF | Statistical | Word importance weighting |
| BM25 | Ranking | Better term frequency handling |
| Jaccard Similarity | Set-based | Fast feature overlap |
| LSI | Semantic | Latent topic discovery |
| Word2Vec | Neural | Deep semantic embeddings |
| **Ensemble (Majority Voting)** | Combined | Balances all strengths |

## Results
- Recommendation retrieval: < 2 seconds
- Diverse recommendations via ensemble approach
- Handles cold-start via content-based methods
