# src/curate_queries.py

import json
import os
from difflib import SequenceMatcher

# Paths
CANDIDATE_PATH = "outputs/candidate_queries.json"
CURATED_PATH = "outputs/curated_queries.json"

# Similarity threshold — queries above this are considered duplicates
SIMILARITY_THRESHOLD = 0.85

# -------------------------------------------------------
# Step 1 — Load candidates
# -------------------------------------------------------

def load_candidates(path):
    with open(path) as f:
        return json.load(f)

# -------------------------------------------------------
# Step 2 — Deduplicate by similarity
# -------------------------------------------------------

def is_similar(a, b, threshold):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio() > threshold

def deduplicate(records, threshold=SIMILARITY_THRESHOLD):
    seen_queries = []
    unique_records = []

    for record in records:
        query = record["query"]
        if any(is_similar(query, seen, threshold) for seen in seen_queries):
            continue
        seen_queries.append(query)
        unique_records.append(record)

    print(f"Before dedup: {len(records)} | After dedup: {len(unique_records)} | Removed: {len(records) - len(unique_records)}")
    return unique_records

# -------------------------------------------------------
# Step 3 — Filter generic queries
# -------------------------------------------------------

GENERIC_TERMS = [
    "aircraft surface",
    "damage visible",
    "surface damage",
    "defect present",
    "defect visible",
    "defect observed",
    "damage observed",
    "damage present",
]

def filter_generic(records):
    filtered = []
    for record in records:
        query_lower = record["query"].lower()
        if any(term in query_lower for term in GENERIC_TERMS):
            continue
        filtered.append(record)

    print(f"After generic filter: {len(filtered)}")
    return filtered

# -------------------------------------------------------
# Step 4 — Sort by tier then label
# -------------------------------------------------------

def sort_records(records):
    return sorted(records, key=lambda r: (r["tier"], r["label"], r["query"]))

# -------------------------------------------------------
# Step 5 — Summary
# -------------------------------------------------------

def print_summary(records):
    from collections import Counter
    tier_counts = Counter(r["tier"] for r in records)
    label_counts = Counter(r["label"] for r in records)

    print("\n--- Tier distribution ---")
    for tier in sorted(tier_counts):
        print(f"  Tier {tier}: {tier_counts[tier]}")

    print("\n--- Label distribution ---")
    for label in sorted(label_counts):
        print(f"  {label}: {label_counts[label]}")

    print(f"\nTotal curated candidates: {len(records)}")

# -------------------------------------------------------
# Main
# -------------------------------------------------------

def run_curation():
    records = load_candidates(CANDIDATE_PATH)
    records = deduplicate(records)
    records = filter_generic(records)
    records = sort_records(records)

    print_summary(records)

    os.makedirs("outputs", exist_ok=True)
    with open(CURATED_PATH, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nSaved to {CURATED_PATH}")
    print("Next: manually review and select 40+ queries, save final set to outputs/eval_queries.json")

if __name__ == "__main__":
    run_curation()