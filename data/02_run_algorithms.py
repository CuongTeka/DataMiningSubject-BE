"""
Step 2: Run K-Means on Full Data
Reads params.json from Step 1, runs K-Means on books and users, exports JSON for mongoimport.

Run in Google Colab OR locally. Expected runtime: 10-20 minutes.
"""

# @title Install dependencies (uncomment for Colab)
# !pip install pymongo scikit-learn -q

import numpy as np
import json
import os
from pymongo import MongoClient

from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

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

PARAMS_PATH = os.path.join(OUTPUT_PATH, "params.json")
REPORT_PATH = os.path.join(OUTPUT_PATH, "ALGORITHM_REPORT.md")
RANDOM_STATE = 42


# ============================================================================
# LOAD PARAMETERS
# ============================================================================

def load_params():
    with open(PARAMS_PATH) as f:
        params = json.load(f)
    print(f"Loaded parameters from {PARAMS_PATH}")
    for k, v in params.items():
        if k != "sample_sizes":
            print(f"  {k}: {v}")
    return params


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


def export_json(data, filepath):
    """Write list of dicts as JSON array file for mongoimport."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, default=str)
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  Exported: {filepath} ({len(data):,} docs, {size_mb:.1f} MB)")
    return filepath


# ============================================================================
# K-MEANS (Books)
# ============================================================================

def run_kmeans(books, n_clusters):
    print(f"\n{'='*60}")
    print(f"K-MEANS (Books) — K={n_clusters}")
    print(f"{'='*60}")

    isbns, features = extract_book_features(books)
    X = StandardScaler().fit_transform(features)

    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        batch_size=2048,
        n_init=3,
        max_iter=100,
    )
    labels = kmeans.fit_predict(X)

    # Generate labels from centroids
    feat_scaler = StandardScaler().fit(features)
    centroids = feat_scaler.inverse_transform(kmeans.cluster_centers_)
    cluster_labels = {}
    for i, c in enumerate(centroids):
        avg_r, count, avg_y, avg_len, avg_std = c
        # print(f"Cluster {i}: Rating={avg_r:.2f}, Reviews={count:.1f}, Year={avg_y:.0f}, Len={avg_len:.0f}, Std={avg_std:.2f}")
        if count < 0.5 or avg_r < 0.1:
            if int(avg_y) == 0:
                label = f"unrated-missing-year (C{i})"
            else:
                label = f"unrated-historical-circa-{int(avg_y)}"
                
        else:
            if avg_r >= 4.0:
                qual = "highly-rated"
            elif avg_r >= 3.0:
                qual = "average-rated"
            else:
                qual = "low-rated"
                
            if count >= 10:
                pop = "popular"
            else:
                pop = "niche"
                
            label = f"{qual}-{pop}"
        
        cluster_labels[i] = label

    unique, counts = np.unique(labels, return_counts=True)
    for cid, count in zip(unique, counts):
        print(f"  Cluster {cid} ({cluster_labels[cid]}): {count:,} books")

    return {isbn: (int(lid), cluster_labels[lid]) for isbn, lid in zip(isbns, labels)}


# ============================================================================
# K-MEANS (Users)
# ============================================================================

def run_kmeans_users(users):
    print(f"\n{'='*60}")
    print(f"K-MEANS (Users) — K=3")
    print(f"{'='*60}")

    user_ids, features = [], []
    for user in users:
        uid = user.get("user_id", "")
        age = user.get("demographics", {}).get("age") or 0
        has_country = 1 if user.get("location", {}).get("features", {}).get("has_country_flag") else 0
        user_ids.append(uid)
        features.append([age, has_country])

    X = StandardScaler().fit_transform(features)
    km = MiniBatchKMeans(n_clusters=3, random_state=RANDOM_STATE, batch_size=2048, n_init=3)
    labels = km.fit_predict(X)

    feat_scaler = StandardScaler().fit(features)
    centroids = feat_scaler.inverse_transform(km.cluster_centers_)
    u_labels = {}
    for i, c in enumerate(centroids):
        if c[0] < 25: u_labels[i] = "young-readers"
        elif c[0] < 45: u_labels[i] = "adult-readers"
        else: u_labels[i] = "senior-readers"

    unique, counts = np.unique(labels, return_counts=True)
    for cid, count in zip(unique, counts):
        print(f"  Cluster {cid} ({u_labels[cid]}): {count:,} users")

    return {uid: (int(lid), u_labels[lid]) for uid, lid in zip(user_ids, labels)}


# ============================================================================
# MERGE RESULTS INTO DOCUMENTS
# ============================================================================

def merge_book_results(books, km_results):
    """Merge K-Means results into book documents in RAM."""
    print(f"\n  Merging results into {len(books):,} book documents...")
    updated = 0
    for book in books:
        isbn = book.get("isbn", "")
        book.pop("_id", None)  # mongoimport will regenerate

        if isbn in km_results:
            cid, clabel = km_results[isbn]
            book["cluster_id"] = cid
            book["cluster_label"] = clabel
            updated += 1

    print(f"  Merged: {updated:,} books updated")
    return books


def merge_user_results(users, u_results):
    """Merge K-Means results into user documents in RAM."""
    print(f"\n  Merging results into {len(users):,} user documents...")
    updated = 0
    for user in users:
        uid = user.get("user_id", "")
        user.pop("_id", None)

        if uid in u_results:
            cid, clabel = u_results[uid]
            user["cluster_id"] = cid
            user["cluster_label"] = clabel
            updated += 1

    print(f"  Merged: {updated:,} users updated")
    return users


# ============================================================================
# GENERATE REPORT
# ============================================================================

def generate_report(params, n_books, n_ratings, n_users):
    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

    report = f"""# Data Mining Algorithm Report

## Dataset Summary

| Collection | Count |
|------------|-------|
| Books | {n_books:,} |
| Ratings | {n_ratings:,} |
| Users | {n_users:,} |

## Parameter Selection

| Algorithm | Parameter | Value | Selection Method |
|-----------|-----------|-------|------------------|
| K-Means (Books) | K | {params['kmeans_k']} | Silhouette Score (K=4..15, min K=4) |
| K-Means (Users) | K | 3 | Domain knowledge |

### Evaluation Sample Sizes
- Books: {params['sample_sizes']['books']:,}

## 1. K-Means Clustering (Books)

**Features**: avg_rating, review_count, year, avg_review_length, rating_std
**Method**: MiniBatchKMeans with StandardScaler
**K = {params['kmeans_k']}**, Silhouette = {params['kmeans_silhouette']:.4f}

**Cluster Labels**:
- `highly-rated-popular` — avg rating >= 4.0, review count >= 5
- `highly-rated-niche` — avg rating >= 4.0, few reviews
- `average-rated-popular` — avg rating >= 3.0, review count >= 10
- `average-rated` — avg rating >= 3.0
- `recent-low-rated` — published after 2005, lower ratings
- `classic-low-rated` — older publications, lower ratings

## 2. K-Means (Users)

**Features**: age, has_country_flag
**K = 3**: young-readers, adult-readers, senior-readers
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Report: {REPORT_PATH}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 60)
    print("STEP 2: RUN ALGORITHMS (K-Means)")
    print(f"Mode: {RUN_MODE}")
    print("=" * 60)

    params = load_params()

    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=30000)
    db = client[DB_NAME]
    print(f"Connected to {DB_NAME}")

    # Load data
    books = list(db.books.find({}))
    ratings = list(db.ratings.find({}))
    users = list(db.users.find({}))
    print(f"Books: {len(books):,}  Ratings: {len(ratings):,}  Users: {len(users):,}")

    # Run algorithms
    km_results = run_kmeans(books, params["kmeans_k"])
    u_results = run_kmeans_users(users)

    # Merge in RAM + export JSON
    books = merge_book_results(books, km_results)
    users = merge_user_results(users, u_results)

    print(f"\n{'='*60}")
    print(f"EXPORTING JSON FILES")
    print(f"{'='*60}")

    books_path = export_json(books, os.path.join(OUTPUT_PATH, "books.json"))
    users_path = export_json(users, os.path.join(OUTPUT_PATH, "users.json"))

    # Generate report
    # generate_report(params, len(books), len(ratings), len(users))

    # Print import instructions
    print(f"\n{'='*60}")
    print("DONE")
    # print(f"{'='*60}")
    # print(f"  mongoimport --db {DB_NAME} --collection books --file \"{books_path}\" --jsonArray --drop")
    # print(f"  mongoimport --db {DB_NAME} --collection users --file \"{users_path}\" --jsonArray --drop")
    # print(f"{'='*60}")
    print(f"{'='*60}")

    client.close()


if __name__ == "__main__":
    main()
