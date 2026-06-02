"""
Step 2: Run K-Means + Apriori on Full Data
Reads params.json from Step 1, runs both algorithms, exports JSON for mongoimport.

Run in Google Colab OR locally. Expected runtime: 10-20 minutes.
"""

# @title Install dependencies (uncomment for Colab)
# !pip install pymongo scikit-learn mlxtend -q

import pandas as pd
import numpy as np
import json
import os
from pymongo import MongoClient
# from pymongo import UpdateOne  # Uncomment if using old direct-write approach
from collections import Counter, defaultdict

from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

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

PARAMS_PATH = os.path.join(OUTPUT_PATH, "params_low.json")
REPORT_PATH = os.path.join(OUTPUT_PATH, "ALGORITHM_REPORT.md")
RANDOM_STATE = 42
TOP_N_RULES = 5
APRIORI_MIN_ITEM_FREQ = 3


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
    print(f"  Unique items: {len(item_counts)} -> Popular (freq >= {min_freq}): {len(popular_items)}")

    filtered = []
    for t in transactions:
        kept = [item for item in t if item in popular_items]
        if len(kept) >= 2:
            filtered.append(kept)

    print(f"  Transactions: {len(transactions):,} -> {len(filtered):,}")
    return filtered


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
        avg_r, count, avg_y, avg_len = c
        if avg_r >= 4.0:
            label = "high-rated"
        elif avg_r >= 3.0:
            label = "medium-rated"
        elif count > 10:
            label = "popular-mixed"
        elif avg_y > 2005:
            label = "recent-books"
        else:
            label = "classic-books"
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
# APRIORI (Association Rules)
# ============================================================================

def run_apriori(ratings, min_support, min_confidence):
    print(f"\n{'='*60}")
    print(f"APRIORI — support={min_support}, confidence={min_confidence}")
    print(f"{'='*60}")

    user_books = defaultdict(set)
    for r in ratings:
        rating = r.get("rating")
        if rating is not None and rating >= 4:
            user_books[r["user_id"]].add(r["isbn"])

    raw_transactions = [list(b) for b in user_books.values() if 2 <= len(b) <= 15]
    print(f"  Raw transactions: {len(raw_transactions):,}")

    if len(raw_transactions) < 50:
        print("  Not enough transactions, skipping...")
        return {}, 0, 0

    transactions = filter_transactions_by_item_freq(raw_transactions, APRIORI_MIN_ITEM_FREQ)

    if len(transactions) < 50:
        print("  Not enough transactions after filtering, skipping...")
        return {}, 0, 0

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_enc = pd.DataFrame(te_array, columns=te.columns_)
    print(f"  One-hot matrix: {df_enc.shape[0]} x {df_enc.shape[1]}")
    print(f"  Memory: {df_enc.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")

    del raw_transactions, transactions, te_array

    freq = apriori(df_enc, min_support=min_support, use_colnames=True)
    print(f"  Frequent itemsets: {len(freq):,}")

    if len(freq) == 0:
        del df_enc
        return {}, 0, 0

    n_itemsets = len(freq)
    rules = association_rules(freq, metric="confidence", min_threshold=min_confidence)
    print(f"  Rules: {len(rules):,}")

    del df_enc, freq

    if len(rules) == 0:
        return {}, 0, 0

    result = defaultdict(list)
    for _, rule in rules.iterrows():
        for a in rule["antecedents"]:
            for c in rule["consequents"]:
                if a != c:
                    result[a].append({
                        "related_isbn": c,
                        "confidence": float(round(rule["confidence"], 4)),
                        "support": float(round(rule["support"], 4)),
                        "lift": float(round(rule["lift"], 4)),
                    })

    for isbn in result:
        result[isbn] = sorted(result[isbn], key=lambda x: x["confidence"], reverse=True)[:TOP_N_RULES]

    print(f"  Books with rules: {len(result):,}")
    return dict(result), len(rules), n_itemsets


# ============================================================================
# OLD APPROACH: DIRECT MONGODB WRITE (slow, use only if needed)
# ============================================================================

# def safe_bulk_write(collection, ops, max_retries=3):
#     """Retry bulk_write on connection errors."""
#     for attempt in range(max_retries):
#         try:
#             collection.bulk_write(ops)
#             return True
#         except Exception as e:
#             if attempt < max_retries - 1:
#                 print(f"    [retry {attempt+1}/{max_retries}] {type(e).__name__}: {e}")
#                 import time; time.sleep(5)
#             else:
#                 print(f"    [FAILED after {max_retries} retries] {e}")
#                 return False

# def update_books(db, books, km_results, ap_results):
#     """Write algorithm results directly to MongoDB via bulk_write."""
#     print(f"\n  Updating books in MongoDB...")
#     ops, updated, failed = [], 0, 0
#     BATCH = 300
#     for book in books:
#         isbn = book.get("isbn", "")
#         update = {}
#         if isbn in km_results:
#             cid, clabel = km_results[isbn]
#             update["cluster_id"] = cid
#             update["cluster_label"] = clabel
#         if isbn in ap_results:
#             update["association_rules"] = ap_results[isbn]
#         if update:
#             ops.append(UpdateOne({"isbn": isbn}, {"$set": update}))
#             updated += 1
#         if len(ops) >= BATCH:
#             if not safe_bulk_write(db.books, ops):
#                 failed += len(ops)
#             ops = []
#             print(f"    {updated:,} books...")
#     if ops:
#         if not safe_bulk_write(db.books, ops):
#             failed += len(ops)
#     print(f"  Done: {updated:,} books updated ({failed} failed)")

# def update_users(db, users, u_results):
#     """Write K-Means results directly to MongoDB via bulk_write."""
#     print(f"\n  Updating users in MongoDB...")
#     ops, updated, failed = [], 0, 0
#     BATCH = 500
#     for user in users:
#         uid = user.get("user_id", "")
#         if uid in u_results:
#             cid, clabel = u_results[uid]
#             ops.append(UpdateOne({"user_id": uid}, {"$set": {"cluster_id": cid, "cluster_label": clabel}}))
#             updated += 1
#         if len(ops) >= BATCH:
#             if not safe_bulk_write(db.users, ops):
#                 failed += len(ops)
#             ops = []
#             print(f"    {updated:,} users...")
#     if ops:
#         if not safe_bulk_write(db.users, ops):
#             failed += len(ops)
#     print(f"  Done: {updated:,} users updated ({failed} failed)")


# ============================================================================
# NEW APPROACH: EXPORT JSON -> mongoimport (fast)
# ============================================================================

def merge_book_results(books, km_results, ap_results):
    """Merge algorithm results into book documents in RAM, then export JSON."""
    print(f"\n  Merging results into {len(books):,} book documents...")
    updated = 0
    for book in books:
        isbn = book.get("isbn", "")
        book.pop("_id", None)  # mongoimport will regenerate

        if isbn in km_results:
            cid, clabel = km_results[isbn]
            book["cluster_id"] = cid
            book["cluster_label"] = clabel

        if isbn in ap_results:
            book["association_rules"] = ap_results[isbn]

        if isbn in km_results or isbn in ap_results:
            updated += 1

    print(f"  Merged: {updated:,} books updated")
    return books


def merge_user_results(users, u_results):
    """Merge K-Means results into user documents in RAM, then export JSON."""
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

def generate_report(params, n_books, n_ratings, n_users, n_rules, n_itemsets):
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
| K-Means (Books) | K | {params['kmeans_k']} | Silhouette Score (K=2..15) |
| K-Means (Users) | K | 3 | Domain knowledge |
| Apriori | min_support | {params['apriori_support']} | Rules count >= 10 |
| Apriori | min_confidence | {params['apriori_confidence']} | Fixed |

### Evaluation Sample Sizes
- Books: {params['sample_sizes']['books']:,}
- Transactions: {params['sample_sizes']['transactions']:,}

## 1. K-Means Clustering (Books)

**Features**: avg_rating, review_count, year, avg_review_length
**Method**: MiniBatchKMeans with StandardScaler
**K = {params['kmeans_k']}**, Silhouette = {params['kmeans_silhouette']:.4f}

**Cluster Labels**:
- `high-rated` — avg rating >= 4.0
- `medium-rated` — avg rating >= 3.0
- `popular-mixed` — high review count
- `recent-books` — published after 2005
- `classic-books` — older publications

## 2. Apriori (Association Rules)

**Method**: Books rated >= 4 by same user form transactions
**Memory optimization**: Filtered to books appearing in 3+ transactions
**min_support = {params['apriori_support']}**, min_confidence = {params['apriori_confidence']}
**Frequent itemsets**: {n_itemsets:,}
**Rules generated**: {n_rules:,}

**Output**: `association_rules[]` with `related_isbn`, `confidence`, `support`, `lift`

## 3. K-Means (Users)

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
    print("STEP 2: RUN ALGORITHMS (K-Means + Apriori)")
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
    ap_results, n_rules, n_itemsets = run_apriori(ratings, params["apriori_support"], params["apriori_confidence"])
    u_results = run_kmeans_users(users)

    # --- NEW: Merge in RAM + export JSON (fast) ---
    books = merge_book_results(books, km_results, ap_results)
    users = merge_user_results(users, u_results)

    print(f"\n{'='*60}")
    print(f"EXPORTING JSON FILES")
    print(f"{'='*60}")

    # books_path = export_json(books, os.path.join(OUTPUT_PATH, "books.json"))
    # users_path = export_json(users, os.path.join(OUTPUT_PATH, "users.json"))

    # Generate report
    generate_report(params, len(books), len(ratings), len(users), n_rules, n_itemsets)

    # Print import instructions
    print(f"\n{'='*60}")
    print("DONE — Now import with mongoimport:")
    print(f"{'='*60}")
    # print(f"  mongoimport --db {DB_NAME} --collection books --file \"{books_path}\" --jsonArray --drop")
    # print(f"  mongoimport --db {DB_NAME} --collection users --file \"{users_path}\" --jsonArray --drop")
    print(f"{'='*60}")

    # --- OLD: Direct MongoDB write (slow, uncomment if needed) ---
    # from pymongo import UpdateOne
    # update_books(db, books, km_results, ap_results)
    # update_users(db, users, u_results)

    client.close()


if __name__ == "__main__":
    main()
