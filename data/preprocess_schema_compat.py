"""
Bookstore Data Preprocessing Pipeline - Schema-Compatible
Outputs JSON files that match Mongoose schemas exactly.

Run in Google Colab - upload raw CSVs to /content/drive/MyDrive/kpdl/
"""

# @title Install dependencies (uncomment for Colab)
# !pip install beautifulsoup4 -q

import pandas as pd
import numpy as np
from bs4 import BeautifulSoup
import re, json, os
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================
DRIVE_PATH = '/content/drive/MyDrive/kpdl'
OUTPUT_PATH = '/content/drive/MyDrive/kpdl/output'
os.makedirs(OUTPUT_PATH, exist_ok=True)

FILES = {
    'books': f'{DRIVE_PATH}/Books.csv',
    'ratings': f'{DRIVE_PATH}/Ratings.csv',
    'users': f'{DRIVE_PATH}/Users.csv',
    'reviews': f'{DRIVE_PATH}/amazon_book_reviews_200k.csv',
    'inventory': f'{DRIVE_PATH}/bookstore_inventory.csv',
}

MAX_REVIEWS_PER_BOOK = 50  # Cap to avoid MongoDB doc size limit (16MB)


# ============================================================================
# CSV READER WITH ENCODING HANDLING
# ============================================================================

def read_csv(filepath):
    """Read CSV with encoding fallback to fix mojibake (broken German/French chars)."""
    for enc in ['utf-8', 'latin-1']:
        try:
            df = pd.read_csv(filepath, low_memory=False, encoding=enc)
            print(f"  Encoding: {enc}")
            return df
        except UnicodeDecodeError:
            continue
    df = pd.read_csv(filepath, low_memory=False, encoding='latin-1')
    print(f"  Encoding: latin-1 (fallback)")
    return df


def fix_mojibake(text):
    """Fix broken characters in Book-Crossing CSV (corrupted umlauts).

    Pattern: Ã?Â¤ = C3 3F C2 A4 (a '?' inserted into UTF-8 sequence).
    The Ã? prefix is stripped, leaving Â¤ which maps to ä.
    """
    if not isinstance(text, str):
        return text
    # Corrupted: Ã?ÂX -> ÂX -> correct char
    # Step 1: Remove the injected Ã? before Â
    text = text.replace('\u00c3?\u00c2', '\u00c2')
    # Step 2: Decode remaining double-byte sequences (ÂX -> char)
    double_bytes = {
        '\u00c2\xa4': 'ä',  # ä
        '\u00c2\xb6': 'ö',  # ö
        '\u00c2\xbc': 'ü',  # ü
        '\u00c2\x9f': 'ß',  # ß
        '\u00c2\xa9': 'é',  # é
        '\u00c2\xa2': 'â',  # â
        '\u00c2\xae': '®',  # ®
        '\u00c2\xa7': '§',  # §
    }
    for bad, good in double_bytes.items():
        text = text.replace(bad, good)
    return text


# ============================================================================
# TEXT CLEANING UTILITIES
# ============================================================================

def clean_review_text(text):
    """Remove HTML tags, normalize whitespace, escape sequences."""
    if not isinstance(text, str) or pd.isna(text):
        return ""
    try:
        soup = BeautifulSoup(text, 'html.parser')
        cleaned = soup.get_text(separator=' ', strip=True)
    except Exception:
        cleaned = str(text).replace('<', '').replace('>', '')
    cleaned = re.sub(r'\\+"', '', cleaned)
    cleaned = ' '.join(cleaned.split())
    return cleaned.strip()


def has_html_tags(text):
    """Check if original text contained HTML."""
    if not isinstance(text, str):
        return False
    return bool(re.search(r'<[a-zA-Z][^>]*>', text))


def tokenize(text):
    """Simple whitespace + lowercase tokenizer for processed_tokens."""
    if not isinstance(text, str) or not text:
        return []
    tokens = re.findall(r'[a-zA-Z]+', text.lower())
    return [t for t in tokens if len(t) > 2]


# ============================================================================
# LOCATION PARSING
# ============================================================================

def parse_location(raw_loc):
    """
    Parse 'city, state, country' format into schema-compatible nested object.
    Returns dict matching: location.{raw, normalized_city, country_code, features}
    """
    if not isinstance(raw_loc, str) or pd.isna(raw_loc) or raw_loc.strip().lower() in ('n/a', 'nan', ''):
        return {
            'raw': '',
            'normalized_city': '',
            'country_code': '',
            'features': {
                'has_country_flag': False,
                'region_code': '',
            }
        }

    raw = raw_loc.strip()
    parts = [p.strip() for p in raw.split(',')]

    city = parts[0] if len(parts) > 0 else ''
    country = parts[-1].strip() if len(parts) > 1 else ''

    country_code = ''
    if len(country) == 2 and country.isalpha():
        country_code = country.upper()

    normalized_city = city.title().strip() if city else ''

    region_code = ''
    if len(parts) >= 3:
        region_code = parts[1].strip()

    return {
        'raw': raw,
        'normalized_city': normalized_city,
        'country_code': country_code,
        'features': {
            'has_country_flag': bool(country_code),
            'region_code': region_code,
        }
    }


def classify_age_group(age):
    """Classify age into groups for the demographics.age_group field."""
    if pd.isna(age) or age is None:
        return None
    try:
        age = int(float(age))
        if age < 25:
            return 'young'
        elif age < 50:
            return 'middle'
        else:
            return 'senior'
    except (ValueError, TypeError):
        return None


# ============================================================================
# DATASET PROCESSORS
# ============================================================================

def process_books(filepath):
    """
    Process Books.csv -> schema-compatible JSON.
    Schema fields: isbn, title, author, author_normalized, year, publisher,
                   image_urls, reviews[], cluster_id, cluster_label,
                   predicted_category, knn_confidence, association_rules
    """
    print(f"\n{'='*60}")
    print(f"Processing Books: {filepath}")
    print(f"{'='*60}")

    df = read_csv(filepath)
    print(f"  Loaded {len(df):,} rows")

    records = []
    for _, row in df.iterrows():
        isbn = str(row.get('ISBN', '')).strip()
        if not isbn:
            continue

        title = fix_mojibake(str(row.get('Book-Title', '')).strip())
        author = fix_mojibake(str(row.get('Book-Author', '')).strip())

        year = None
        try:
            y = row.get('Year-Of-Publication')
            if pd.notna(y):
                year = int(float(y))
                if year < 0 or year > 10000:
                    year = None
        except (ValueError, TypeError):
            pass

        doc = {
            'isbn': isbn,
            'title': title,
            'author': author,
            'author_normalized': author.lower() if author else '',
            'year': year,
            'publisher': fix_mojibake(str(row.get('Publisher', '')).strip()) if pd.notna(row.get('Publisher')) else '',
            'image_urls': {
                'small': str(row.get('Image-URL-S', '')).strip() if pd.notna(row.get('Image-URL-S')) else '',
                'medium': str(row.get('Image-URL-M', '')).strip() if pd.notna(row.get('Image-URL-M')) else '',
                'large': str(row.get('Image-URL-L', '')).strip() if pd.notna(row.get('Image-URL-L')) else '',
            },
            'reviews': [],  # Will be populated later
            # Algorithm fields (populated by run_algorithms.py)
            'cluster_id': None,
            'cluster_label': None,
            'association_rules': [],
        }
        records.append(doc)

    print(f"  Processed {len(records):,} book documents")
    return records


def process_reviews(filepath):
    """
    Process amazon_book_reviews_200k.csv.
    Returns dict: {isbn: [review_doc, ...]}
    Schema for each review: id, raw_text, cleaned_text, text_length,
                            has_content, rating, processed_tokens, sentiment, sentiment_score, metadata
    """
    print(f"\n{'='*60}")
    print(f"Processing Reviews: {filepath}")
    print(f"{'='*60}")

    df = read_csv(filepath)
    print(f"  Loaded {len(df):,} rows")

    reviews_by_isbn = defaultdict(list)
    processed = 0

    for _, row in df.iterrows():
        isbn = str(row.get('product', '')).strip()
        if not isbn:
            continue

        # Skip if we already have enough reviews for this book
        if len(reviews_by_isbn[isbn]) >= MAX_REVIEWS_PER_BOOK:
            continue

        raw_text = str(row.get('text', '')) if pd.notna(row.get('text')) else ''
        cleaned = clean_review_text(raw_text)
        tokens = tokenize(cleaned)

        rating = None
        try:
            r = row.get('rating')
            if pd.notna(r):
                rating = float(r)
        except (ValueError, TypeError):
            pass

        review_doc = {
            'id': str(row.get('id', '')).strip(),
            'raw_text': raw_text[:5000],
            'cleaned_text': cleaned[:5000],
            'text_length': len(cleaned),
            'has_content': len(cleaned) > 0,
            'rating': rating,
            'processed_tokens': tokens,
            'metadata': {
                'length': len(cleaned),
                'has_html_tags': has_html_tags(raw_text),
            }
        }

        reviews_by_isbn[isbn].append(review_doc)
        processed += 1

    print(f"  Processed {processed:,} reviews across {len(reviews_by_isbn):,} unique ISBNs")
    print(f"  Capped at {MAX_REVIEWS_PER_BOOK} reviews per book")
    return dict(reviews_by_isbn)


def merge_reviews_into_books(books, reviews_by_isbn):
    """Attach matching reviews to each book document."""
    print(f"\n  Merging reviews into books...")
    matched = 0
    for book in books:
        isbn = book['isbn']
        if isbn in reviews_by_isbn:
            book['reviews'] = reviews_by_isbn[isbn]
            matched += 1

    print(f"  Matched reviews to {matched:,} books")
    return books


def process_ratings(filepath):
    """
    Process Ratings.csv -> schema-compatible JSON.
    Schema: user_id, isbn, rating, createdAt
    """
    print(f"\n{'='*60}")
    print(f"Processing Ratings: {filepath}")
    print(f"{'='*60}")

    df = read_csv(filepath)
    print(f"  Loaded {len(df):,} rows")

    records = []
    for _, row in df.iterrows():
        user_id = str(row.get('User-ID', '')).strip()
        isbn = str(row.get('ISBN', '')).strip()
        if not user_id or not isbn:
            continue

        rating = None
        try:
            r = row.get('Book-Rating')
            if pd.notna(r):
                r = int(float(r))
                if 0 <= r <= 10:
                    rating = -(-r // 2) if r > 0 else 0  # 0 stays 0, 1-10 → 1-5
                else:
                    rating = None
        except (ValueError, TypeError):
            pass

        records.append({
            'user_id': user_id,
            'isbn': isbn,
            'rating': rating,
        })

    print(f"  Processed {len(records):,} rating documents")
    return records


def process_users(filepath):
    """
    Process Users.csv -> schema-compatible JSON.
    Schema: user_id, demographics, location, preferences, cluster_id, cluster_label
    """
    print(f"\n{'='*60}")
    print(f"Processing Users: {filepath}")
    print(f"{'='*60}")

    df = read_csv(filepath)
    if 'Location' in df.columns:
        df['Location'] = df['Location'].replace('n/a', np.nan).astype(str).str.strip()

    print(f"  Loaded {len(df):,} rows")

    records = []
    for _, row in df.iterrows():
        user_id = str(row.get('User-ID', '')).strip()
        if not user_id:
            continue

        age = None
        try:
            a = row.get('Age')
            if pd.notna(a):
                age = int(float(a))
                if age < 0 or age > 150:
                    age = None
        except (ValueError, TypeError):
            pass

        loc = parse_location(row.get('Location', ''))

        doc = {
            'user_id': user_id,
            'demographics': {
                'age': age,
                'age_group': classify_age_group(age),
                'has_age_data': age is not None,
            },
            'location': loc,
            'preferences': [],
            # K-Means clustering fields (populated by run_algorithms.py)
            'cluster_id': None,
            'cluster_label': None,
        }
        records.append(doc)

    print(f"  Processed {len(records):,} user documents")
    return records


def process_inventory(filepath):
    """
    Process bookstore_inventory.csv -> schema-compatible JSON.
    Computes month-over-month trend_up and change_percent per SKU.
    Schema: month_key, sku, sales_data, metrics
    """
    print(f"\n{'='*60}")
    print(f"Processing Inventory: {filepath}")
    print(f"{'='*60}")

    df = read_csv(filepath)
    print(f"  Loaded {len(df):,} rows")

    def safe_num(val):
        try:
            v = float(val)
            return v if not pd.isna(v) else None
        except (ValueError, TypeError):
            return None

    # Pass 1: Build raw records grouped by SKU
    sku_data = {}  # {sku: [(month_sort_key, month_key, qty, extended_retail, doc), ...]}

    for _, row in df.iterrows():
        sku = str(row.get('sku', '')).strip()
        if not sku:
            continue

        month_raw = str(row.get('month', ''))
        month_key = ''
        if month_raw and month_raw != 'nan':
            try:
                parts = month_raw.split('-')
                if len(parts) >= 2:
                    month_key = f"{parts[1]}/{parts[0]}"
            except Exception:
                month_key = month_raw[:7]

        qty = safe_num(row.get('qty'))
        extended_retail = safe_num(row.get('extended_retail'))

        doc = {
            'month_key': month_key,
            'sku': sku,
            'sales_data': {
                'qty': qty,
                'unit_cost': safe_num(row.get('unit_cost')),
                'unit_price': safe_num(row.get('unit_price')),
                'extended_retail': extended_retail,
            },
            'metrics': {
                'trend_up': None,
                'change_percent': None,
            },
        }

        # Sort key: YYYYMM format for chronological ordering
        try:
            m_parts = month_key.split('/')
            sort_key = int(f"{m_parts[1]}{m_parts[0]}") if len(m_parts) == 2 else 0
        except (ValueError, IndexError):
            sort_key = 0

        if sku not in sku_data:
            sku_data[sku] = []
        sku_data[sku].append((sort_key, month_key, qty, extended_retail, doc))

    # Pass 2: Sort by month and compute metrics per SKU
    records = []
    for sku, entries in sku_data.items():
        entries.sort(key=lambda x: x[0])  # Sort chronologically

        for i, (sort_key, month_key, qty, retail, doc) in enumerate(entries):
            if i > 0:
                prev_qty = entries[i-1][2]
                prev_retail = entries[i-1][3]

                # Trend up: qty increased vs previous month
                if qty is not None and prev_qty is not None:
                    doc['metrics']['trend_up'] = qty > prev_qty

                # Change percent: retail change vs previous month
                if retail is not None and prev_retail is not None and prev_retail > 0:
                    doc['metrics']['change_percent'] = round(
                        ((retail - prev_retail) / prev_retail) * 100, 2
                    )

            records.append(doc)

    print(f"  Processed {len(records):,} inventory documents")
    print(f"  Computed trends for {sum(1 for r in records if r['metrics']['trend_up'] is not None):,} records")
    return records


# ============================================================================
# JSON EXPORT (MongoDB-compatible)
# ============================================================================

def export_json(data, filename):
    """Write list of dicts as JSON array file for mongoimport."""
    filepath = os.path.join(OUTPUT_PATH, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, default=str)
    size_mb = os.path.getsize(filepath) / (1024 * 1024)
    print(f"  Exported: {filepath} ({len(data):,} docs, {size_mb:.2f} MB)")
    return filepath


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    print("=" * 60)
    print("BOOKSTORE DATA PREPROCESSOR - Schema-Compatible")
    print("=" * 60)

    # 1. Process books
    books = process_books(FILES['books'])

    # 2. Process reviews and merge into books
    reviews_map = process_reviews(FILES['reviews'])
    books = merge_reviews_into_books(books, reviews_map)

    # 3. Process ratings
    ratings = process_ratings(FILES['ratings'])

    # 4. Process users
    users = process_users(FILES['users'])

    # 5. Process inventory
    inventory = process_inventory(FILES['inventory'])

    # 6. Export all as JSON
    print(f"\n{'='*60}")
    print("EXPORTING JSON FILES")
    print(f"{'='*60}")

    export_json(books, 'books.json')
    export_json(ratings, 'ratings.json')
    export_json(users, 'users.json')
    export_json(inventory, 'inventory.json')

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"  Books (with embedded reviews): {len(books):,}")
    total_reviews = sum(len(b['reviews']) for b in books)
    print(f"  Total reviews embedded:        {total_reviews:,}")
    print(f"  Ratings:                       {len(ratings):,}")
    print(f"  Users:                         {len(users):,}")
    print(f"  Inventory:                     {len(inventory):,}")
    print(f"\n  Output directory: {OUTPUT_PATH}")
    print(f"\n  NEXT STEP: Import into MongoDB with:")
    print(f"    mongoimport --uri <URI> --collection books --file {OUTPUT_PATH}/books.json --jsonArray")
    print(f"    mongoimport --uri <URI> --collection ratings --file {OUTPUT_PATH}/ratings.json --jsonArray")
    print(f"    mongoimport --uri <URI> --collection users --file {OUTPUT_PATH}/users.json --jsonArray")
    print(f"    mongoimport --uri <URI> --collection inventory --file {OUTPUT_PATH}/inventory.json --jsonArray")
    print(f"\n  THEN: Run run_algorithms.py to populate algorithm fields")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
