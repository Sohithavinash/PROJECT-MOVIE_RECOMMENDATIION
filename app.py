"""
app.py — Flask Web Application
Movie Recommendation System using Ensemble Learning
"""

import os
import pickle
from flask import Flask, request, jsonify, render_template_string

from mrs_ensemble_learning import (
    ensemble_recommend, fetch_poster, load_models, MODEL_PATH
)

app = Flask(__name__)

# Load pre-trained models
df = None
models_dict = None

if os.path.exists(MODEL_PATH):
    try:
        df, models_dict = load_models(MODEL_PATH)
        print(f"[✓] Models loaded. {len(df)} movies available.")
    except Exception as e:
        print(f"[!] Error loading models: {e}")
else:
    print(f"[!] Model not found at {MODEL_PATH}. Run train.py first.")


# ──────────────────────────────────────────────
# HTML TEMPLATE
# ──────────────────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Movie Recommendation System</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Nunito:wght@400;600;700&display=swap');

  * { margin: 0; padding: 0; box-sizing: border-box; }

  body {
    font-family: 'Nunito', sans-serif;
    background: #0d0d0d;
    color: #f0f0f0;
    min-height: 100vh;
    overflow-x: hidden;
  }

  /* Hero banner */
  .hero {
    position: relative;
    text-align: center;
    padding: 80px 20px 50px;
    background: linear-gradient(to bottom, rgba(0,0,0,0.85), #0d0d0d),
                url('https://wallpapercat.com/w/full/d/c/9/49065-3840x2160-desktop-4k-movie-clapper-wallpaper-image.jpg') center/cover no-repeat;
  }
  .hero h1 {
    font-family: 'Bebas Neue', sans-serif;
    font-size: clamp(2.5rem, 8vw, 5rem);
    letter-spacing: 4px;
    line-height: 1;
    background: linear-gradient(135deg, #e74c3c, #f39c12);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
  }
  .hero p.tagline {
    margin-top: 12px;
    font-size: 1rem;
    color: #aaa;
    letter-spacing: 2px;
    text-transform: uppercase;
  }

  /* Search */
  .search-box {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 12px;
    margin-top: 35px;
    flex-wrap: wrap;
  }
  .search-box input {
    width: 380px;
    max-width: 90vw;
    padding: 14px 20px;
    border-radius: 50px;
    border: 2px solid #333;
    background: #1a1a1a;
    color: #f0f0f0;
    font-size: 1rem;
    outline: none;
    transition: border-color 0.3s;
  }
  .search-box input:focus { border-color: #e74c3c; }
  .search-box input::placeholder { color: #666; }

  button.rec-btn {
    padding: 14px 30px;
    border-radius: 50px;
    border: none;
    background: linear-gradient(135deg, #e74c3c, #c0392b);
    color: white;
    font-size: 1rem;
    font-weight: 700;
    cursor: pointer;
    transition: transform 0.2s, box-shadow 0.2s;
  }
  button.rec-btn:hover {
    transform: scale(1.06);
    box-shadow: 0 0 25px rgba(231, 76, 60, 0.5);
  }

  /* Status */
  #status {
    text-align: center;
    margin-top: 15px;
    color: #e74c3c;
    font-size: 0.9rem;
    min-height: 20px;
  }

  /* Results */
  #results {
    max-width: 1100px;
    margin: 40px auto;
    padding: 0 20px;
  }
  #results h2 {
    font-family: 'Bebas Neue', sans-serif;
    font-size: 1.8rem;
    letter-spacing: 2px;
    color: #e74c3c;
    margin-bottom: 20px;
    border-left: 4px solid #e74c3c;
    padding-left: 15px;
  }
  .movie-grid {
    display: flex;
    gap: 20px;
    flex-wrap: wrap;
  }
  .movie-card {
    width: 160px;
    cursor: pointer;
    transition: transform 0.25s;
  }
  .movie-card:hover { transform: scale(1.08); }
  .movie-card img {
    width: 160px;
    height: 240px;
    object-fit: cover;
    border-radius: 10px;
    border: 2px solid #222;
  }
  .movie-card p {
    margin-top: 8px;
    font-size: 0.85rem;
    font-weight: 600;
    text-align: center;
    color: #ddd;
    line-height: 1.3;
  }

  footer {
    text-align: center;
    padding: 30px;
    color: #444;
    font-size: 0.8rem;
    margin-top: 60px;
  }
</style>
</head>
<body>

<div class="hero">
  <h1>Movie Recommendation System</h1>
  <p class="tagline">Powered by Ensemble Learning — TF-IDF · BM25 · LSI · Word2Vec · Jaccard</p>

  <div class="search-box">
    <input type="text" id="movieInput" placeholder="Enter a movie title (e.g. The Dark Knight)"
           onkeydown="if(event.key==='Enter') recommend()">
    <button class="rec-btn" onclick="recommend()">✨ Recommend</button>
  </div>
  <p id="status"></p>
</div>

<div id="results"></div>

<footer>
  GITAM School of Technology · Ensemble Learning Capstone Project · 2025
</footer>

<script>
async function recommend() {
  const input   = document.getElementById('movieInput');
  const status  = document.getElementById('status');
  const results = document.getElementById('results');
  const title   = input.value.trim();

  if (!title) {
    status.textContent = 'Please enter a movie title.';
    return;
  }

  status.textContent = '🎬 Fetching recommendations...';
  results.innerHTML  = '';

  try {
    const resp = await fetch('/recommend', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ movie: title })
    });
    const data = await resp.json();

    if (data.error) {
      status.textContent = '⚠️ ' + data.error;
      return;
    }

    status.textContent = '';

    // Build grid
    let html = `<h2>Top 5 Recommended Movies for "<em>${data.movie}</em>"</h2>
                <div class="movie-grid">`;

    data.recommendations.forEach(rec => {
      html += `
        <div class="movie-card">
          <img src="${rec.poster_url}" alt="${rec.title}"
               onerror="this.src='https://via.placeholder.com/160x240?text=No+Poster'">
          <p>${rec.title}</p>
        </div>`;
    });

    html += '</div>';
    results.innerHTML = html;

  } catch(err) {
    status.textContent = '❌ Error: ' + err.message;
  }
}
</script>
</body>
</html>
"""


# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────
@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/recommend', methods=['POST'])
def recommend():
    if df is None or models_dict is None:
        return jsonify({
            'error': 'Models not loaded. Please run train.py first.'
        }), 503

    data  = request.get_json()
    movie = data.get('movie', '').strip()

    if not movie:
        return jsonify({'error': "Missing 'movie' parameter"}), 400

    recs = ensemble_recommend(movie, df, models_dict, top_n=5)

    if not recs:
        return jsonify({'error': f'Movie not found in dataset. Try another title.'}), 404

    # Fetch posters
    recommendations = []
    for title in recs:
        poster_url = fetch_poster(title)
        recommendations.append({'title': title, 'poster_url': poster_url})

    return jsonify({'movie': movie, 'recommendations': recommendations})


@app.route('/movies')
def list_movies():
    """Return list of all available movie titles."""
    if df is None:
        return jsonify({'error': 'Models not loaded'}), 503
    return jsonify({'movies': df['title'].tolist()})


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'models_loaded': models_dict is not None,
        'movie_count': len(df) if df is not None else 0
    })


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
if __name__ == '__main__':
    print("\n Movie Recommendation System starting...")
    print("  Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
