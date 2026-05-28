"""
Data Mining Algorithms Pipeline with Evaluation
Runs K-Means, Naive Bayes, Apriori/FP-Growth, and KNN on book data in MongoDB Atlas.
Includes parameter evaluation (Elbow, Silhouette, CV accuracy) for reports.

Run in Google Colab AFTER data has been imported to MongoDB Atlas.
"""

# @title Install dependencies (uncomment for Colab)
# !pip install pymongo scikit-learn mlxtend matplotlib -q

import pandas as pd
import numpy as np
import json
import os
from pymongo import MongoClient, UpdateOne
from collections import Counter, defaultdict

# Scikit-learn imports
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, silhouette_score

# MLxtend for Apriori
from mlxtend.frequent_patterns import apriori, association_rules as apriori_rules
from mlxtend.preprocessing import TransactionEncoder

# Plotting (Colab)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
# CONFIGURATION
# ============================================================================
MONGO_URI = "mongodb+srv://bookstorecluster_db_user:uiVGqBUojL8PkAex@bookstorecluster.6bctxlr.mongodb.net/"
DB_NAME = "BookstoreCluster"

# These will be set by evaluation functions
KMEANS_CLUSTERS = None
KNN_NEIGHBORS = None
APRIORI_MIN_SUPPORT = 0.005
APRIORI_MIN_CONFIDENCE = 0.1
TOP_N_RULES = 5
RANDOM_STATE = 42

PLOT_DIR = "/content/drive/MyDrive/kpdl/output/plots"
REPORT_PATH = "/content/drive/MyDrive/kpdl/output/ALGORITHM_REPORT.md"

# ============================================================================
# CONNECT TO MONGODB
# ============================================================================

def connect_db():
    client = MongoClient(MONGO_URI)
    db = client[DB_NAME]
    print(f"Connected to MongoDB Atlas: {DB_NAME}")
    return client, db


# ============================================================================
# LOAD DATA FROM MONGODB
# ============================================================================

def load_books(db):
    books = list(db.books.find({}))
    print(f"Loaded {len(books):,} books from MongoDB")
    return books


def load_ratings(db):
    ratings = list(db.ratings.find({}))
    print(f"Loaded {len(ratings):,} ratings from MongoDB")
    return ratings


def load_users(db):
    users = list(db.users.find({}))
    print(f"Loaded {len(users):,} users from MongoDB")
    return users


# ============================================================================
# FEATURE EXTRACTION HELPERS
# ============================================================================

def extract_book_features(books):
    """Extract numeric features for clustering/classification."""
    isbns = []
    features = []
    publishers = []

    for book in books:
        isbn = book.get("isbn", "")
        year = book.get("year") or 0
        reviews = book.get("reviews", [])
        publisher = str(book.get("publisher", "")).strip().lower()

        review_count = len(reviews)
        avg_rating = 0
        avg_review_len = 0

        if reviews:
            rats = [r.get("rating", 0) for r in reviews if r.get("rating") is not None]
            avg_rating = np.mean(rats) if rats else 0
            lengths = [r.get("text_length", 0) for r in reviews]
            avg_review_len = np.mean(lengths) if lengths else 0

        isbns.append(isbn)
        features.append([avg_rating, review_count, year, avg_review_len])
        publishers.append(publisher)

    return isbns, np.array(features), publishers


# ============================================================================
# EVALUATION 1: K-MEANS — Elbow Method + Silhouette Score
# ============================================================================

def evaluate_kmeans(X_scaled, k_range=range(2, 16)):
    """
    Evaluate K-Means for different K values.
    Returns dict with inertia, silhouette scores, and best K.
    Plots Elbow and Silhouette charts.
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION: K-MEANS — Elbow + Silhouette")
    print(f"{'='*60}")
    print(f"  Testing K = {k_range.start} to {k_range.stop - 1}...")

    inertias = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10, max_iter=300)
        labels = km.fit_predict(X_scaled)
        inertia = km.inertia_
        sil = silhouette_score(X_scaled, labels, sample_size=min(5000, len(X_scaled)), random_state=RANDOM_STATE)
        inertias.append(inertia)
        silhouettes.append(sil)
        print(f"    K={k:2d}  |  Inertia: {inertia:12,.0f}  |  Silhouette: {sil:.4f}")

    # Best K by silhouette
    best_idx = np.argmax(silhouettes)
    best_k = list(k_range)[best_idx]
    best_sil = silhouettes[best_idx]
    print(f"\n  Best K = {best_k} (Silhouette = {best_sil:.4f})")

    # Plot Elbow
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=6)
    ax1.axvline(x=best_k, color="r", linestyle="--", alpha=0.7, label=f"Best K={best_k}")
    ax1.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax1.set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=12)
    ax1.set_title("Elbow Method", fontsize=14, fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(list(k_range), silhouettes, "gs-", linewidth=2, markersize=6)
    ax2.axvline(x=best_k, color="r", linestyle="--", alpha=0.7, label=f"Best K={best_k}")
    ax2.set_xlabel("Number of Clusters (K)", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.set_title("Silhouette Score vs K", fontsize=14, fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "kmeans_evaluation.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {plot_path}")

    return {
        "best_k": best_k,
        "best_silhouette": best_sil,
        "k_values": list(k_range),
        "inertias": inertias,
        "silhouettes": silhouettes,
        "plot_path": plot_path,
    }


# ============================================================================
# EVALUATION 2: KNN — Cross-Validation Accuracy
# ============================================================================

def evaluate_knn(X_labeled, y_labeled, k_range=range(1, 21)):
    """
    Evaluate KNN for different K values using 5-fold cross-validation.
    Returns dict with CV accuracies and best K.
    Plots accuracy vs K chart.
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION: KNN — Cross-Validation Accuracy")
    print(f"{'='*60}")
    print(f"  Testing K = {k_range.start} to {k_range.stop - 1}...")

    cv_means = []
    cv_stds = []

    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
        scores = cross_val_score(knn, X_labeled, y_labeled, cv=5, scoring="accuracy")
        cv_means.append(scores.mean())
        cv_stds.append(scores.std())
        print(f"    K={k:2d}  |  CV Accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

    best_idx = np.argmax(cv_means)
    best_k = list(k_range)[best_idx]
    best_acc = cv_means[best_idx]
    print(f"\n  Best K = {best_k} (CV Accuracy = {best_acc:.4f})")

    # Plot
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    k_list = list(k_range)
    ax.errorbar(k_list, cv_means, yerr=cv_stds, fmt="bo-", linewidth=2, markersize=6, capsize=3)
    ax.axvline(x=best_k, color="r", linestyle="--", alpha=0.7, label=f"Best K={best_k}")
    ax.set_xlabel("Number of Neighbors (K)", fontsize=12)
    ax.set_ylabel("Cross-Validation Accuracy", fontsize=12)
    ax.set_title("KNN: CV Accuracy vs K", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "knn_evaluation.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {plot_path}")

    return {
        "best_k": best_k,
        "best_accuracy": best_acc,
        "k_values": k_list,
        "cv_means": cv_means,
        "cv_stds": cv_stds,
        "plot_path": plot_path,
    }


# ============================================================================
# EVALUATION 3: APRIORI — Support/Confidence Sweep
# ============================================================================

def evaluate_apriori(transactions, support_range=None):
    """
    Evaluate Apriori for different min_support values.
    Returns dict with rule counts and best thresholds.
    Plots rules generated vs support.
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION: APRIORI — Support Threshold Sweep")
    print(f"{'='*60}")

    if support_range is None:
        support_range = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_array, columns=te.columns_)

    results = []

    for supp in support_range:
        try:
            freq = apriori(df_encoded, min_support=supp, use_colnames=True)
            if len(freq) > 0:
                rules = apriori_rules(freq, metric="confidence", min_threshold=0.1)
                n_rules = len(rules)
                n_items = len(freq)
            else:
                n_rules = 0
                n_items = 0
        except Exception:
            n_rules = 0
            n_items = 0

        results.append({
            "support": supp,
            "frequent_itemsets": n_items,
            "rules": n_rules,
        })
        print(f"    support={supp:.3f}  |  Itemsets: {n_items:5d}  |  Rules: {n_rules:5d}")

    # Pick best: highest support that still generates >= 10 rules
    best = None
    for r in results:
        if r["rules"] >= 10:
            best = r
            break
    if best is None:
        best = min(results, key=lambda x: abs(x["rules"] - 10)) if any(r["rules"] > 0 for r in results) else results[-1]

    print(f"\n  Chosen min_support = {best['support']} ({best['rules']} rules)")

    # Plot
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    supports = [r["support"] for r in results]
    rules_count = [r["rules"] for r in results]
    ax.bar(range(len(supports)), rules_count, color="steelblue", edgecolor="navy", alpha=0.8)
    ax.set_xticks(range(len(supports)))
    ax.set_xticklabels([f"{s:.3f}" for s in supports], rotation=45)
    ax.axhline(y=10, color="r", linestyle="--", alpha=0.7, label="Min useful rules (10)")
    ax.set_xlabel("Min Support Threshold", fontsize=12)
    ax.set_ylabel("Number of Association Rules", fontsize=12)
    ax.set_title("Apriori: Rules Generated vs Min Support", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "apriori_evaluation.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {plot_path}")

    return {
        "best_support": best["support"],
        "best_rules": best["rules"],
        "sweep_results": results,
        "plot_path": plot_path,
    }


# ============================================================================
# EVALUATION 4: NAIVE BAYES — Alpha Tuning
# ============================================================================

def evaluate_naive_bayes(X_train, y_train, alphas=None):
    """
    Evaluate Naive Bayes for different alpha (smoothing) values.
    Returns dict with accuracies and best alpha.
    Plots accuracy vs alpha.
    """
    print(f"\n{'='*60}")
    print(f"EVALUATION: NAIVE BAYES — Alpha Smoothing Tuning")
    print(f"{'='*60}")

    if alphas is None:
        alphas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )

    results = []

    for alpha in alphas:
        nb = MultinomialNB(alpha=alpha)
        nb.fit(X_tr, y_tr)
        acc = nb.score(X_te, y_te)
        results.append({"alpha": alpha, "accuracy": acc})
        print(f"    alpha={alpha:5.2f}  |  Accuracy: {acc:.4f}")

    best = max(results, key=lambda x: x["accuracy"])
    print(f"\n  Best alpha = {best['alpha']} (Accuracy = {best['accuracy']:.4f})")

    # Plot
    os.makedirs(PLOT_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot([r["alpha"] for r in results], [r["accuracy"] for r in results],
            "mo-", linewidth=2, markersize=8)
    ax.axvline(x=best["alpha"], color="r", linestyle="--", alpha=0.7,
               label=f"Best alpha={best['alpha']}")
    ax.set_xlabel("Alpha (Smoothing Parameter)", fontsize=12)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_title("Naive Bayes: Accuracy vs Alpha", fontsize=14, fontweight="bold")
    ax.set_xscale("log")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "naive_bayes_evaluation.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved: {plot_path}")

    return {
        "best_alpha": best["alpha"],
        "best_accuracy": best["accuracy"],
        "alpha_results": results,
        "plot_path": plot_path,
    }


# ============================================================================
# ALGORITHM 1: K-MEANS CLUSTERING (Books)
# ============================================================================

def run_kmeans_books(books, n_clusters):
    """Cluster books by features. Returns dict: {isbn: (cluster_id, cluster_label)}"""
    print(f"\n{'='*60}")
    print(f"ALGORITHM 1: K-MEANS CLUSTERING (Books) — K={n_clusters}")
    print(f"{'='*60}")

    isbns, features, _ = extract_book_features(books)
    X = np.array(features)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=10,
        max_iter=300,
    )
    labels = kmeans.fit_predict(X_scaled)

    # Generate cluster labels from centroids
    centroid_features = scaler.inverse_transform(kmeans.cluster_centers_)
    cluster_labels = {}
    for i, centroid in enumerate(centroid_features):
        avg_r, count, avg_y, avg_len = centroid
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
    print(f"  Cluster distribution:")
    for cid, count in zip(unique, counts):
        print(f"    Cluster {cid} ({cluster_labels[cid]}): {count:,} books")

    result = {}
    for isbn, label_id in zip(isbns, labels):
        result[isbn] = (int(label_id), cluster_labels[label_id])

    return result


# ============================================================================
# ALGORITHM 2: NAIVE BAYES (Review Sentiment)
# ============================================================================

def run_naive_bayes(books, best_alpha):
    """Classify review sentiment. Returns dict: {isbn: [(review_id, sentiment, score), ...]}"""
    print(f"\n{'='*60}")
    print(f"ALGORITHM 2: NAIVE BAYES (Review Sentiment) — alpha={best_alpha}")
    print(f"{'='*60}")

    train_texts = []
    train_labels = []

    for book in books:
        for review in book.get("reviews", []):
            cleaned = review.get("cleaned_text", "")
            rating = review.get("rating")
            if not cleaned or len(cleaned) < 10:
                continue
            if rating is not None:
                if rating >= 4:
                    train_texts.append(cleaned)
                    train_labels.append("positive")
                elif rating <= 2:
                    train_texts.append(cleaned)
                    train_labels.append("negative")
                else:
                    train_texts.append(cleaned)
                    train_labels.append("neutral")

    print(f"  Training samples: {len(train_texts):,}")

    if len(train_texts) < 100:
        print("  Not enough training data, skipping...")
        return {}

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        min_df=2,
        max_df=0.95,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(train_texts)
    y_train = np.array(train_labels)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_train, y_train, test_size=0.2, random_state=RANDOM_STATE, stratify=y_train
    )

    nb = MultinomialNB(alpha=best_alpha)
    nb.fit(X_tr, y_tr)
    accuracy = nb.score(X_te, y_te)
    print(f"  Naive Bayes accuracy: {accuracy:.2%}")
    print(f"\n  Classification Report:")
    report = classification_report(y_te, nb.predict(X_te), zero_division=0)
    print(report)

    # Predict ALL reviews
    all_review_data = []
    for book in books:
        isbn = book.get("isbn", "")
        for review in book.get("reviews", []):
            cleaned = review.get("cleaned_text", "")
            rid = review.get("id", "")
            if cleaned and len(cleaned) >= 10:
                all_review_data.append((isbn, rid, cleaned))

    all_texts = [d[2] for d in all_review_data]
    X_all = vectorizer.transform(all_texts)
    all_predictions = nb.predict(X_all)
    all_probs = nb.predict_proba(X_all)
    classes = nb.classes_

    result = defaultdict(list)
    for i, (isbn, rid, _) in enumerate(all_review_data):
        pred = all_predictions[i]
        prob_idx = list(classes).index(pred)
        score = float(round(all_probs[i][prob_idx], 4))
        result[isbn].append((rid, pred, score))

    print(f"  Classified {sum(len(v) for v in result.values()):,} reviews")
    return dict(result), accuracy, report


# ============================================================================
# ALGORITHM 3: APRIORI / FP-GROWTH (Association Rules)
# ============================================================================

def run_apriori(ratings, min_support, min_confidence):
    """Find association rules. Returns dict: {isbn: [{related_isbn, confidence, support, lift}, ...]}"""
    print(f"\n{'='*60}")
    print(f"ALGORITHM 3: APRIORI (Association Rules) — support={min_support}, confidence={min_confidence}")
    print(f"{'='*60}")

    user_books = defaultdict(set)
    for r in ratings:
        if r.get("rating") is not None and r["rating"] >= 4:
            user_books[r["user_id"]].add(r["isbn"])

    transactions = [list(books) for books in user_books.values() if len(books) >= 2]
    print(f"  Transactions: {len(transactions):,}")

    if len(transactions) < 50:
        print("  Not enough transactions, skipping...")
        return {}

    te = TransactionEncoder()
    te_array = te.fit(transactions).transform(transactions)
    df_encoded = pd.DataFrame(te_array, columns=te.columns_)

    frequent_itemsets = apriori(df_encoded, min_support=min_support, use_colnames=True)
    print(f"  Frequent itemsets: {len(frequent_itemsets):,}")

    if len(frequent_itemsets) == 0:
        return {}

    rules = apriori_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    print(f"  Association rules: {len(rules):,}")

    if len(rules) == 0:
        return {}

    result = defaultdict(list)
    for _, rule in rules.iterrows():
        antecedents = frozenset(rule["antecedents"])
        consequents = frozenset(rule["consequents"])
        conf = float(round(rule["confidence"], 4))
        supp = float(round(rule["support"], 4))
        lift = float(round(rule["lift"], 4))

        for isbn_a in antecedents:
            for isbn_b in consequents:
                if isbn_a != isbn_b:
                    result[isbn_a].append({
                        "related_isbn": isbn_b,
                        "confidence": conf,
                        "support": supp,
                        "lift": lift,
                    })

    for isbn in result:
        result[isbn] = sorted(result[isbn], key=lambda x: x["confidence"], reverse=True)[:TOP_N_RULES]

    print(f"  Books with rules: {len(result):,}")
    return dict(result), len(rules), len(frequent_itemsets)


# ============================================================================
# ALGORITHM 4: KNN CLASSIFICATION (Book Category)
# ============================================================================

def run_knn(books, n_neighbors):
    """Predict book category. Returns dict: {isbn: (predicted_category, confidence)}"""
    print(f"\n{'='*60}")
    print(f"ALGORITHM 4: KNN CLASSIFICATION (Book Category) — K={n_neighbors}")
    print(f"{'='*60}")

    isbns, features, publishers = extract_book_features(books)

    pub_counts = Counter(publishers)
    top_publishers = {p for p, c in pub_counts.most_common(15) if c >= 20}

    labeled_indices = []
    labeled_labels = []

    for i, pub in enumerate(publishers):
        if pub in top_publishers and pub != "nan" and pub != "":
            labeled_indices.append(i)
            labeled_labels.append(pub)

    print(f"  Labeled samples: {len(labeled_indices):,}")

    if len(labeled_indices) < 50:
        print("  Not enough labeled data, skipping...")
        return {}

    X = np.array(features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    le = LabelEncoder()
    y = le.fit_transform(labeled_labels)

    X_labeled = X_scaled[labeled_indices]
    y_labeled = y

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_labeled, y_labeled, test_size=0.2, random_state=RANDOM_STATE, stratify=y_labeled
    )

    knn = KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")
    knn.fit(X_tr, y_tr)
    accuracy = knn.score(X_te, y_te)
    print(f"  KNN accuracy: {accuracy:.2%}")
    print(f"\n  Classification Report:")
    report = classification_report(y_te, knn.predict(X_te), target_names=le.classes_, zero_division=0)
    print(report)

    # Predict ALL books
    all_probs = knn.predict_proba(X_scaled)
    all_preds = knn.predict(X_scaled)

    result = {}
    for i, isbn in enumerate(isbns):
        pred_label = le.inverse_transform([all_preds[i]])[0]
        prob_idx = all_preds[i]
        confidence = float(round(all_probs[i][prob_idx], 4))
        result[isbn] = (pred_label, confidence)

    print(f"  Predicted categories for {len(result):,} books")
    return result, accuracy, report


# ============================================================================
# UPDATE MONGODB
# ============================================================================

def update_books_mongodb(db, books, kmeans_results, nb_results, apriori_results, knn_results):
    """Write all algorithm results back to MongoDB books collection."""
    print(f"\n{'='*60}")
    print(f"UPDATING MONGODB - BOOKS")
    print(f"{'='*60}")

    bulk_ops = []
    updated = 0

    for book in books:
        isbn = book.get("isbn", "")
        update_fields = {}

        if isbn in kmeans_results:
            cid, clabel = kmeans_results[isbn]
            update_fields["cluster_id"] = cid
            update_fields["cluster_label"] = clabel

        if isbn in knn_results:
            category, confidence = knn_results[isbn]
            update_fields["predicted_category"] = category
            update_fields["knn_confidence"] = confidence

        if isbn in apriori_results:
            update_fields["association_rules"] = apriori_results[isbn]

        if isbn in nb_results:
            sentiment_map = {rid: (sent, score) for rid, sent, score in nb_results[isbn]}
            reviews = book.get("reviews", [])
            for j, review in enumerate(reviews):
                rid = review.get("id", "")
                if rid in sentiment_map:
                    sent, score = sentiment_map[rid]
                    update_fields[f"reviews.{j}.sentiment"] = sent
                    update_fields[f"reviews.{j}.sentiment_score"] = score

        if update_fields:
            bulk_ops.append(UpdateOne({"isbn": isbn}, {"$set": update_fields}))
            updated += 1

        if len(bulk_ops) >= 500:
            db.books.bulk_write(bulk_ops)
            bulk_ops = []
            print(f"  Updated {updated:,} books...")

    if bulk_ops:
        db.books.bulk_write(bulk_ops)

    print(f"  Done. Updated {updated:,} books total.")


def update_users_mongodb(db, users, kmeans_results):
    """Write K-Means results to MongoDB users collection."""
    print(f"\n{'='*60}")
    print(f"UPDATING MONGODB - USERS")
    print(f"{'='*60}")

    bulk_ops = []
    updated = 0

    for user in users:
        uid = user.get("user_id", "")
        if uid in kmeans_results:
            cid, clabel = kmeans_results[uid]
            bulk_ops.append(
                UpdateOne({"user_id": uid}, {"$set": {"cluster_id": cid, "cluster_label": clabel}})
            )
            updated += 1

        if len(bulk_ops) >= 500:
            db.users.bulk_write(bulk_ops)
            bulk_ops = []
            print(f"  Updated {updated:,} users...")

    if bulk_ops:
        db.users.bulk_write(bulk_ops)

    print(f"  Done. Updated {updated:,} users total.")


# ============================================================================
# GENERATE ALGORITHM REPORT
# ============================================================================

def generate_report(eval_kmeans, eval_knn, eval_apriori, eval_nb,
                    nb_accuracy, nb_report, knn_accuracy, knn_report,
                    n_books, n_reviews, n_ratings, n_users,
                    n_apriori_rules, n_apriori_itemsets):
    """Generate ALGORITHM_REPORT.md with all evaluation results."""
    print(f"\n{'='*60}")
    print(f"GENERATING REPORT")
    print(f"{'='*60}")

    os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

    # Build K-Means table
    kmeans_table = "| K | Inertia | Silhouette Score |\n|---|---------|------------------|\n"
    for k, inertia, sil in zip(eval_kmeans["k_values"], eval_kmeans["inertias"], eval_kmeans["silhouettes"]):
        marker = " **<-- best**" if k == eval_kmeans["best_k"] else ""
        kmeans_table += f"| {k} | {inertia:,.0f} | {sil:.4f}{marker} |\n"

    # Build KNN table
    knn_table = "| K | CV Accuracy | Std Dev |\n|---|-------------|----------|\n"
    for k, acc, std in zip(eval_knn["k_values"], eval_knn["cv_means"], eval_knn["cv_stds"]):
        marker = " **<-- best**" if k == eval_knn["best_k"] else ""
        knn_table += f"| {k} | {acc:.4f} | {std:.4f}{marker} |\n"

    # Build Apriori table
    apriori_table = "| Min Support | Frequent Itemsets | Rules Generated |\n|-------------|------------------|------------------|\n"
    for r in eval_apriori["sweep_results"]:
        marker = " **<-- chosen**" if r["support"] == eval_apriori["best_support"] else ""
        apriori_table += f"| {r['support']:.3f} | {r['frequent_itemsets']} | {r['rules']}{marker} |\n"

    # Build NB table
    nb_table = "| Alpha | Accuracy |\n|-------|----------|\n"
    for r in eval_nb["alpha_results"]:
        marker = " **<-- best**" if r["alpha"] == eval_nb["best_alpha"] else ""
        nb_table += f"| {r['alpha']:.2f} | {r['accuracy']:.4f}{marker} |\n"

    report = f"""# Data Mining Algorithm Report

## Dataset Summary

| Collection | Count |
|------------|-------|
| Books | {n_books:,} |
| Reviews (embedded, max 50/book) | {n_reviews:,} |
| Ratings | {n_ratings:,} |
| Users | {n_users:,} |

---

## 1. K-Means Clustering (Books)

### Purpose
Cluster books into groups based on features: **average rating**, **review count**, **publication year**, and **average review length**. Used for inventory segmentation and book grouping.

### Features
- `avg_rating`: Mean rating from embedded reviews
- `review_count`: Number of reviews per book
- `year`: Publication year
- `avg_review_length`: Mean text length of reviews

### Method
1. Standardize features using `StandardScaler` (zero mean, unit variance)
2. Run K-Means for K = 2 to 15
3. Evaluate each K using:
   - **Elbow Method**: Plot inertia (within-cluster sum of squares) vs K. The "elbow" where inertia stops decreasing rapidly indicates the optimal K.
   - **Silhouette Score**: Measures cohesion vs separation. Range [-1, 1], higher is better.
4. Select K with the highest Silhouette Score

### Evaluation Results

{kmeans_table}

### Decision
**Selected K = {eval_kmeans['best_k']}** with Silhouette Score = {eval_kmeans['best_silhouette']:.4f}

### Output Fields
- `cluster_id`: Integer cluster assignment (0 to K-1)
- `cluster_label`: Descriptive label (e.g., "high-rated", "popular-mixed", "recent-books", "classic-books")

---

## 2. Naive Bayes (Review Sentiment Classification)

### Purpose
Classify book reviews as **positive**, **negative**, or **neutral** sentiment. Used for understanding review polarity and sentiment analysis.

### Method
1. Label reviews based on star ratings:
   - Rating 4-5 → "positive"
   - Rating 1-2 → "negative"
   - Rating 3 → "neutral"
2. Convert text to TF-IDF features (max 5000 features, English stop words removed)
3. Train Multinomial Naive Bayes with different alpha (smoothing) values
4. 80/20 train/test split with stratification

### Evaluation: Alpha Tuning

{nb_table}

### Decision
**Selected alpha = {eval_nb['best_alpha']}** with accuracy = {eval_nb['best_accuracy']:.4f}

### Final Model Performance (alpha={eval_nb['best_alpha']})

**Accuracy: {nb_accuracy:.2%}**

```
{nb_report}
```

### Output Fields
- `reviews[].sentiment`: "positive", "negative", or "neutral"
- `reviews[].sentiment_score`: Confidence probability (0-1)

---

## 3. Apriori / FP-Growth (Association Rules)

### Purpose
Discover books frequently rated together by users. If a user highly rates book A, they often also highly rate book B. Used for book recommendations ("Readers who liked X also liked Y").

### Method
1. Build transactions: each user's books with rating >= 4 form one transaction
2. Filter to users with 2+ highly-rated books (transactions need at least 2 items)
3. Run Apriori algorithm with different min_support thresholds
4. Generate association rules with min_confidence = {APRIORI_MIN_CONFIDENCE}

### Evaluation: Support Threshold Sweep

{apriori_table}

### Decision
**Selected min_support = {eval_apriori['best_support']}** producing **{eval_apriori['best_rules']}** association rules from **{n_apriori_itemsets}** frequent itemsets.

### Output Fields
- `association_rules[]`: Array of rules, each with:
  - `related_isbn`: ISBN of the associated book
  - `confidence`: P(Y|X) — probability of Y given X
  - `support`: P(X and Y) — proportion of transactions containing both
  - `lift`: confidence / P(Y) — values > 1 indicate positive association

---

## 4. KNN Classification (Book Category Prediction)

### Purpose
Predict a book's category (using publisher as a proxy label) based on its features. Used for automatic categorization of books without explicit genre tags.

### Features
Same as K-Means: avg_rating, review_count, year, avg_review_length

### Method
1. Use publisher as category label (top 15 publishers with 20+ books)
2. Standardize features with StandardScaler
3. Evaluate KNN for K = 1 to 20 using 5-fold cross-validation
4. Select K with highest CV accuracy
5. Final model uses `weights="distance"` (closer neighbors weighted more)

### Evaluation: Cross-Validation Accuracy

{knn_table}

### Decision
**Selected K = {eval_knn['best_k']}** with CV Accuracy = {eval_knn['best_accuracy']:.4f}

### Final Model Performance (K={eval_knn['best_k']})

**Accuracy: {knn_accuracy:.2%}**

```
{knn_report}
```

### Output Fields
- `predicted_category`: Predicted publisher/category string
- `knn_confidence`: Prediction confidence (0-1)

---

## 5. K-Means Clustering (Users)

### Purpose
Cluster users by demographics (age, location) for user segmentation. Identifies reader groups like young readers, adult readers, senior readers.

### Features
- `age`: User age (0 if not provided)
- `has_country_flag`: 1 if user provided country, 0 otherwise

### Method
Standard K-Means with K=3 (young/adult/senior reader segments).

### Output Fields
- `cluster_id`: Integer cluster assignment (0-2)
- `cluster_label`: "young-readers", "adult-readers", or "senior-readers"

---

## Algorithm Parameters Summary

| Algorithm | Parameter | Value | Selection Method |
|-----------|-----------|-------|------------------|
| K-Means (Books) | K (clusters) | {eval_kmeans['best_k']} | Silhouette Score |
| Naive Bayes | alpha (smoothing) | {eval_nb['best_alpha']} | Test Accuracy |
| Apriori | min_support | {eval_apriori['best_support']} | Rules count >= 10 |
| Apriori | min_confidence | {APRIORI_MIN_CONFIDENCE} | Fixed threshold |
| KNN | K (neighbors) | {eval_knn['best_k']} | 5-Fold CV Accuracy |
| K-Means (Users) | K (clusters) | 3 | Domain knowledge |

---

## Plots

All evaluation plots saved to: `{PLOT_DIR}/`

- `kmeans_evaluation.png` — Elbow method + Silhouette score
- `knn_evaluation.png` — CV accuracy vs K
- `apriori_evaluation.png` — Rules generated vs min_support
- `naive_bayes_evaluation.png` — Accuracy vs alpha
"""

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  Report saved: {REPORT_PATH}")
    return REPORT_PATH


# ============================================================================
# MAIN
# ============================================================================

def main():
    global KMEANS_CLUSTERS, KNN_NEIGHBORS, APRIORI_MIN_SUPPORT

    print("=" * 60)
    print("DATA MINING ALGORITHMS PIPELINE (WITH EVALUATION)")
    print("=" * 60)

    # 1. Connect & Load
    client, db = connect_db()
    books = load_books(db)
    ratings = load_ratings(db)
    users = load_users(db)

    if not books:
        print("No books found. Import data first.")
        return

    # 2. Extract features
    isbns, features, publishers = extract_book_features(books)
    X = np.array(features)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ================================================================
    # PHASE 1: EVALUATION — Find best parameters
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"PHASE 1: PARAMETER EVALUATION")
    print(f"{'#'*60}")

    # Evaluate K-Means
    eval_kmeans = evaluate_kmeans(X_scaled)
    KMEANS_CLUSTERS = eval_kmeans["best_k"]

    # Evaluate KNN
    pub_counts = Counter(publishers)
    top_publishers = {p for p, c in pub_counts.most_common(15) if c >= 20}
    labeled_indices = [i for i, p in enumerate(publishers) if p in top_publishers and p != "nan" and p != ""]
    labeled_labels = [publishers[i] for i in labeled_indices]

    le = LabelEncoder()
    y = le.fit_transform(labeled_labels)
    X_labeled = X_scaled[labeled_indices]

    eval_knn = evaluate_knn(X_labeled, y)
    KNN_NEIGHBORS = eval_knn["best_k"]

    # Evaluate Apriori
    user_books = defaultdict(set)
    for r in ratings:
        if r.get("rating") is not None and r["rating"] >= 4:
            user_books[r["user_id"]].add(r["isbn"])
    transactions = [list(b) for b in user_books.values() if len(b) >= 2]

    if len(transactions) >= 50:
        eval_apriori = evaluate_apriori(transactions)
        APRIORI_MIN_SUPPORT = eval_apriori["best_support"]
    else:
        eval_apriori = {"best_support": APRIORI_MIN_SUPPORT, "best_rules": 0, "sweep_results": [], "plot_path": ""}

    # Evaluate Naive Bayes
    nb_train_texts = []
    nb_train_labels = []
    for book in books:
        for review in book.get("reviews", []):
            cleaned = review.get("cleaned_text", "")
            rating = review.get("rating")
            if not cleaned or len(cleaned) < 10 or rating is None:
                continue
            if rating >= 4:
                nb_train_texts.append(cleaned)
                nb_train_labels.append("positive")
            elif rating <= 2:
                nb_train_texts.append(cleaned)
                nb_train_labels.append("negative")
            else:
                nb_train_texts.append(cleaned)
                nb_train_labels.append("neutral")

    if len(nb_train_texts) >= 100:
        vectorizer_eval = TfidfVectorizer(max_features=5000, stop_words="english", min_df=2, max_df=0.95, sublinear_tf=True)
        X_nb = vectorizer_eval.fit_transform(nb_train_texts)
        y_nb = np.array(nb_train_labels)
        eval_nb = evaluate_naive_bayes(X_nb, y_nb)
    else:
        eval_nb = {"best_alpha": 1.0, "best_accuracy": 0, "alpha_results": [], "plot_path": ""}

    # ================================================================
    # PHASE 2: RUN ALGORITHMS with best parameters
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"PHASE 2: RUN ALGORITHMS (K-Means K={KMEANS_CLUSTERS}, KNN K={KNN_NEIGHBORS}, Apriori supp={APRIORI_MIN_SUPPORT}, NB alpha={eval_nb['best_alpha']})")
    print(f"{'#'*60}")

    # K-Means on books
    kmeans_book_results = run_kmeans_books(books, KMEANS_CLUSTERS)

    # Naive Bayes
    nb_out = run_naive_bayes(books, eval_nb["best_alpha"])
    nb_results, nb_accuracy, nb_report = nb_out

    # Apriori
    apriori_out = run_apriori(ratings, APRIORI_MIN_SUPPORT, APRIORI_MIN_CONFIDENCE)
    if isinstance(apriori_out, tuple):
        apriori_results, n_apriori_rules, n_apriori_itemsets = apriori_out
    else:
        apriori_results, n_apriori_rules, n_apriori_itemsets = apriori_out, 0, 0

    # KNN
    knn_out = run_knn(books, KNN_NEIGHBORS)
    if isinstance(knn_out, tuple):
        knn_results, knn_accuracy, knn_report = knn_out
    else:
        knn_results, knn_accuracy, knn_report = knn_out, 0, ""

    # K-Means on users
    print(f"\n{'='*60}")
    print(f"K-MEANS CLUSTERING (Users)")
    print(f"{'='*60}")

    user_features = []
    user_ids = []
    for user in users:
        uid = user.get("user_id", "")
        age = user.get("demographics", {}).get("age") or 0
        loc = user.get("location", {})
        has_country = 1 if loc.get("features", {}).get("has_country_flag") else 0
        user_ids.append(uid)
        user_features.append([age, has_country])

    u_results = {}
    if user_features:
        X_u = np.array(user_features)
        scaler_u = StandardScaler()
        X_u_scaled = scaler_u.fit_transform(X_u)

        kmeans_u = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
        u_labels = kmeans_u.fit_predict(X_u_scaled)

        u_centroids = scaler_u.inverse_transform(kmeans_u.cluster_centers_)
        u_cluster_labels = {}
        for i, c in enumerate(u_centroids):
            avg_age = c[0]
            if avg_age < 25:
                u_cluster_labels[i] = "young-readers"
            elif avg_age < 45:
                u_cluster_labels[i] = "adult-readers"
            else:
                u_cluster_labels[i] = "senior-readers"

        for uid, lid in zip(user_ids, u_labels):
            u_results[uid] = (int(lid), u_cluster_labels[lid])

    # ================================================================
    # PHASE 3: UPDATE MONGODB
    # ================================================================
    print(f"\n{'#'*60}")
    print(f"PHASE 3: UPDATE MONGODB")
    print(f"{'#'*60}")

    total_reviews = sum(len(b.get("reviews", [])) for b in books)

    update_books_mongodb(db, books, kmeans_book_results, nb_results, apriori_results, knn_results)
    update_users_mongodb(db, users, u_results)

    # ================================================================
    # PHASE 4: GENERATE REPORT
    # ================================================================
    generate_report(
        eval_kmeans, eval_knn, eval_apriori, eval_nb,
        nb_accuracy, nb_report, knn_accuracy, knn_report,
        n_books=len(books),
        n_reviews=total_reviews,
        n_ratings=len(ratings),
        n_users=len(users),
        n_apriori_rules=n_apriori_rules,
        n_apriori_itemsets=n_apriori_itemsets,
    )

    # Summary
    print(f"\n{'='*60}")
    print("PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"  Best K-Means K:   {KMEANS_CLUSTERS}")
    print(f"  Best KNN K:       {KNN_NEIGHBORS}")
    print(f"  Best NB alpha:    {eval_nb['best_alpha']}")
    print(f"  Apriori support:  {APRIORI_MIN_SUPPORT}")
    print(f"  Books updated:    {len(kmeans_book_results):,}")
    print(f"  Reviews labeled:  {sum(len(v) for v in nb_results.values()):,}")
    print(f"  Rules generated:  {n_apriori_rules:,}")
    print(f"  Report:           {REPORT_PATH}")
    print(f"  Plots:            {PLOT_DIR}/")
    print(f"{'='*60}")

    client.close()
    print("Connection closed.")


if __name__ == "__main__":
    main()
