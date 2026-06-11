"""
Step 1: Parameter Evaluation (FAST - uses sampling)
Runs on a SAMPLE of data to find optimal parameters for K-Means.
Outputs params.json for the full run script.

Run in Google Colab OR locally. Expected runtime: 5-15 minutes.
"""

# @title Install dependencies (uncomment for Colab)
# !pip install pymongo scikit-learn matplotlib -q

import numpy as np
import json
import os
from pymongo import MongoClient

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================
RUN_MODE = "local"  # "colab" or "local"

# MONGO_URI = "mongodb+srv://bookstorecluster_db_user:uiVGqBUojL8PkAex@bookstorecluster.6bctxlr.mongodb.net/"
MONGO_URI = "mongodb://localhost:27017/"
DB_NAME = "Bookstore"

if RUN_MODE == "colab":
    OUTPUT_PATH = "/content/drive/MyDrive/kpdl/output"
else:
    OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

PLOT_DIR = os.path.join(OUTPUT_PATH, "plots")
PARAMS_PATH = os.path.join(OUTPUT_PATH, "params.json")
RANDOM_STATE = 42

K_MIN = 3  # Minimum K


# ============================================================================
# HELPERS
# ============================================================================

def extract_book_features(books):
    """Extract 5 features for K-Means clustering."""
    isbns, features = [], []
    for book in books:
        isbn = book.get("isbn", "")
        year = book.get("year") or 0
        reviews = book.get("reviews", [])

        review_count = len(reviews)
        avg_rating = 0
        avg_review_len = 0
        rating_std = 0
        if reviews:
            rats = [r.get("rating", 0) for r in reviews if r.get("rating") is not None and r.get("rating") > 0]
            avg_rating = np.mean(rats) if rats else 0
            rating_std = np.std(rats) if len(rats) > 1 else 0
            lengths = [r.get("text_length", 0) for r in reviews]
            avg_review_len = np.mean(lengths) if lengths else 0

        isbns.append(isbn)
        features.append([avg_rating, review_count, year, avg_review_len, rating_std])
    return isbns, np.array(features)



# ============================================================================
# K-MEANS EVALUATION
# ============================================================================

def evaluate_kmeans(X_scaled, k_range=range(2, 16)):
    print(f"\n{'='*60}")
    print(f"K-MEANS EVALUATION (sampled)")
    print(f"  Minimum K enforced: {K_MIN}")
    print(f"{'='*60}")

    inertias, silhouettes = [], []
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_scaled), size=min(5000, len(X_scaled)), replace=False
    )
    X_sample = X_scaled[sample_idx]

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_sample, labels[sample_idx], random_state=RANDOM_STATE)
        inertias.append(km.inertia_)
        silhouettes.append(sil)
        marker = " *" if k >= K_MIN else ""
        print(f"  K={k:2d}  Inertia: {km.inertia_:>12,.0f}  Silhouette: {sil:.4f}{marker}")

    # Enforce minimum K: only consider K >= K_MIN
    k_list = list(k_range)
    valid_indices = [i for i, k in enumerate(k_list) if k >= K_MIN]
    best_idx = max(valid_indices, key=lambda i: silhouettes[i])
    best_k = k_list[best_idx]
    best_sil = silhouettes[best_idx]
    print(f"  >> Best K = {best_k} (Silhouette = {best_sil:.4f}) [K >= {K_MIN}]")

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(list(k_range), inertias, "bo-", linewidth=2)
    ax1.axvline(x=best_k, color="r", linestyle="--", alpha=0.7, label=f"Best K={best_k}")
    ax1.set_xlabel("K"); ax1.set_ylabel("Inertia"); ax1.set_title("Elbow Method")
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(list(k_range), silhouettes, "gs-", linewidth=2)
    ax2.axvline(x=best_k, color="r", linestyle="--", alpha=0.7, label=f"Best K={best_k}")
    ax2.set_xlabel("K"); ax2.set_ylabel("Silhouette Score"); ax2.set_title("Silhouette vs K")
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "kmeans_evaluation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Plot: {path}")

    return {"best_k": int(best_k), "best_silhouette": float(best_sil)}


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("STEP 1: PARAMETER EVALUATION (K-Means)")
    print(f"Mode: {RUN_MODE}")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Min K: {K_MIN}")
    print("=" * 60)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    client = MongoClient(
        MONGO_URI,
        serverSelectionTimeoutMS=30000,
        socketTimeoutMS=120000,
        connectTimeoutMS=30000,
        maxPoolSize=10,
    )
    db = client[DB_NAME]
    print(f"Connected to {DB_NAME}")

    all_books = list(db.books.find({}))
    print(f"Books: {len(all_books):,}")

    # Filter to books with reviews
    books_with_reviews = [b for b in all_books if len(b.get("reviews", [])) > 0]
    print(f"Books with reviews: {len(books_with_reviews):,}")

    # K-Means evaluation on all books with reviews
    _, features = extract_book_features(books_with_reviews)
    X = StandardScaler().fit_transform(features)
    eval_kmeans = evaluate_kmeans(X)

    # Save parameters
    params = {
        "kmeans_k": eval_kmeans["best_k"],
        "kmeans_silhouette": eval_kmeans["best_silhouette"],
        "features": ["avg_rating", "review_count", "year", "avg_review_len", "rating_std"],
        "sample_sizes": {
            "books": len(books_with_reviews),
        },
    }

    with open(PARAMS_PATH, "w") as f:
        json.dump(params, f, indent=2)

    print(f"\n{'='*60}")
    print(f"PARAMETERS SAVED TO: {PARAMS_PATH}")
    print(f"{'='*60}")
    for k, v in params.items():
        if k != "sample_sizes":
            print(f"  {k}: {v}")
    print(f"{'='*60}")
    print(f"Next: Run 02_run_algorithms.py to execute with these parameters")
    print(f"{'='*60}")

    client.close()


if __name__ == "__main__":
    main()
