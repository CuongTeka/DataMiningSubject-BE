"""
Step 1: Parameter Evaluation (FAST - uses sampling)
Runs on a SAMPLE of data to find optimal parameters for K-Means and Apriori.
Outputs params.json for the full run script.

Run in Google Colab OR locally. Expected runtime: 5-15 minutes.
"""

# @title Install dependencies (uncomment for Colab)
# !pip install pymongo scikit-learn mlxtend matplotlib -q

import pandas as pd
import numpy as np
import json
import os
from pymongo import MongoClient
from collections import Counter, defaultdict

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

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

SAMPLE_BOOKS = 10000
SAMPLE_USERS = 50000
APRIORI_MIN_ITEM_FREQ = 3


# ============================================================================
# HELPERS
# ============================================================================

def extract_book_features(books):
    isbns, features = [], []
    for book in books:
        isbn = book.get("isbn", "")
        year = book.get("year") or 0
        reviews = book.get("reviews", [])

        review_count = len(reviews)
        avg_rating = 0
        avg_review_len = 0
        if reviews:
            rats = [r.get("rating", 0) for r in reviews if r.get("rating") is not None and r.get("rating") > 0]
            avg_rating = np.mean(rats) if rats else 0
            lengths = [r.get("text_length", 0) for r in reviews]
            avg_review_len = np.mean(lengths) if lengths else 0

        isbns.append(isbn)
        features.append([avg_rating, review_count, year, avg_review_len])
    return isbns, np.array(features)


def filter_transactions_by_item_freq(transactions, min_freq=3):
    """Filter to popular items to prevent OOM in Apriori."""
    item_counts = Counter()
    for t in transactions:
        for item in t:
            item_counts[item] += 1

    popular_items = {item for item, count in item_counts.items() if count >= min_freq}
    print(f"  Unique items before filter: {len(item_counts)}")
    print(f"  Popular items (freq >= {min_freq}): {len(popular_items)}")

    filtered = []
    for t in transactions:
        kept = [item for item in t if item in popular_items]
        if len(kept) >= 2:
            filtered.append(kept)

    print(f"  Transactions after filter: {len(filtered):,} (from {len(transactions):,})")
    return filtered


# ============================================================================
# K-MEANS EVALUATION
# ============================================================================

def evaluate_kmeans(X_scaled, k_range=range(2, 16)):
    print(f"\n{'='*60}")
    print(f"K-MEANS EVALUATION (sampled)")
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
        print(f"  K={k:2d}  Inertia: {km.inertia_:>12,.0f}  Silhouette: {sil:.4f}")

    best_k = list(k_range)[np.argmax(silhouettes)]
    best_sil = max(silhouettes)
    print(f"  >> Best K = {best_k} (Silhouette = {best_sil:.4f})")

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
# APRIORI EVALUATION
# ============================================================================

def evaluate_apriori(transactions):
    print(f"\n{'='*60}")
    print(f"APRIORI EVALUATION (sampled, filtered)")
    print(f"{'='*60}")

    transactions = filter_transactions_by_item_freq(transactions, APRIORI_MIN_ITEM_FREQ)

    if len(transactions) < 50:
        print("  Not enough transactions after filtering")
        return {"best_support": 0.005, "best_rules": 0}

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_enc = pd.DataFrame(te_array, columns=te.columns_)
    print(f"  One-hot matrix: {df_enc.shape[0]} rows x {df_enc.shape[1]} columns")
    print(f"  Memory usage: {df_enc.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

    support_range = [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2]
    results = []

    for supp in support_range:
        try:
            freq = apriori(df_enc, min_support=supp, use_colnames=True)
            if len(freq) > 0:
                rules = association_rules(freq, metric="confidence", min_threshold=0.1)
                n_rules = len(rules)
            else:
                n_rules = 0
        except Exception:
            n_rules = 0
        results.append({"support": supp, "rules": n_rules})
        print(f"  support={supp:.3f}  Rules: {n_rules}")

    best = next((r for r in results if r["rules"] >= 10), results[-1])
    print(f"  >> Chosen min_support = {best['support']} ({best['rules']} rules)")

    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(len(results)), [r["rules"] for r in results], color="steelblue")
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([f"{r['support']:.3f}" for r in results], rotation=45)
    ax.axhline(y=10, color="r", linestyle="--", alpha=0.7, label="Min useful (10)")
    ax.set_xlabel("Min Support"); ax.set_ylabel("Rules"); ax.set_title("Apriori: Rules vs Support")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "apriori_evaluation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Plot: {path}")

    return {"best_support": float(best["support"]), "best_rules": int(best["rules"])}


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("STEP 1: PARAMETER EVALUATION (K-Means + Apriori)")
    print(f"Mode: {RUN_MODE}")
    print(f"Output: {OUTPUT_PATH}")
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
    all_ratings = list(db.ratings.find({}))
    print(f"Books: {len(all_books):,}  Ratings: {len(all_ratings):,}")

    # Sample books
    books_with_reviews = [b for b in all_books if len(b.get("reviews", [])) > 0]
    if len(books_with_reviews) > SAMPLE_BOOKS:
        rng = np.random.RandomState(RANDOM_STATE)
        sample_indices = rng.choice(len(books_with_reviews), SAMPLE_BOOKS, replace=False)
        sampled_books = [books_with_reviews[i] for i in sample_indices]
    else:
        sampled_books = books_with_reviews
    print(f"Sampled books (with reviews): {len(sampled_books):,}")

    # K-Means evaluation
    _, features = extract_book_features(sampled_books)
    X = StandardScaler().fit_transform(features)
    eval_kmeans = evaluate_kmeans(X)

    # Apriori evaluation
    if len(all_ratings) > SAMPLE_USERS:
        rng = np.random.RandomState(RANDOM_STATE)
        rating_sample_idx = rng.choice(len(all_ratings), SAMPLE_USERS, replace=False)
        rating_sample = [all_ratings[i] for i in rating_sample_idx]
    else:
        rating_sample = all_ratings

    user_books = defaultdict(set)
    for r in rating_sample:
        rating = r.get("rating")
        if rating is not None and rating >= 4:
            user_books[r["user_id"]].add(r["isbn"])
    transactions = [list(b) for b in user_books.values() if 2 <= len(b) <= 15]

    if len(transactions) >= 50:
        eval_apriori = evaluate_apriori(transactions)
    else:
        eval_apriori = {"best_support": 0.005, "best_rules": 0}
        print("  Not enough transactions for Apriori, using default support=0.005")

    # Save parameters
    params = {
        "kmeans_k": eval_kmeans["best_k"],
        "kmeans_silhouette": eval_kmeans["best_silhouette"],
        "apriori_support": eval_apriori["best_support"],
        "apriori_rules": eval_apriori["best_rules"],
        "apriori_confidence": 0.1,
        "sample_sizes": {
            "books": len(sampled_books),
            "transactions": len(transactions),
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
