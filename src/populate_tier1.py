# src/populate_tier1.py

import json
import os
import glob

# Paths
ANNOTATIONS_DIR = "data/raw/aircraft_fuselage_coco/annotations"
CURATED_PATH = "outputs/curated_queries.json"
OUTPUT_PATH = "outputs/eval_queries.json"

# -------------------------------------------------------
# Step 1 — Build label to image mapping from annotations
# -------------------------------------------------------

def build_label_image_map(annotations_dir):
    label_map = {}

    for fpath in sorted(glob.glob(os.path.join(annotations_dir, "*.json"))):
        with open(fpath) as f:
            data = json.load(f)

        for item in data:
            image_file = item["image"]
            for ann in item.get("annotations", []):
                label = ann["label"]
                if label not in label_map:
                    label_map[label] = set()
                label_map[label].add(image_file)

    # Convert sets to sorted lists
    return {k: sorted(list(v)) for k, v in label_map.items()}

# -------------------------------------------------------
# Step 2 — Load Tier 1 queries from curated pool
# -------------------------------------------------------

def load_tier1(curated_path, limit=12):
    with open(curated_path) as f:
        records = json.load(f)

    tier1 = [r for r in records if r["tier"] == 1]

    # Balance across labels — 3 per label
    from collections import defaultdict
    by_label = defaultdict(list)
    for r in tier1:
        by_label[r["label"]].append(r)

    selected = []
    per_label = limit // 4
    for label, entries in by_label.items():
        selected.extend(entries[:per_label])

    return selected[:limit]

# -------------------------------------------------------
# Step 3 — Build eval_queries.json with populated Tier 1
# -------------------------------------------------------

def build_eval_queries(tier1_records, label_map):
    eval_queries = []

    for i, record in enumerate(tier1_records):
        label = record["label"]
        relevant = label_map.get(label, [])

        eval_queries.append({
            "query_id": f"q{str(i+1).zfill(3)}",
            "query": record["query"],
            "tier": 1,
            "label": label,
            "ground_truth_method": "label",
            "relevant_images": relevant
        })

    return eval_queries

# -------------------------------------------------------
# Step 4 — Summary
# -------------------------------------------------------

def print_summary(eval_queries, label_map):
    from collections import Counter
    label_counts = Counter(r["label"] for r in eval_queries)

    print("\n--- Tier 1 query distribution ---")
    for label in sorted(label_counts):
        print(f"  {label}: {label_counts[label]} queries | {len(label_map[label])} relevant images each")

    print(f"\nTotal Tier 1 queries: {len(eval_queries)}")

# -------------------------------------------------------
# Main
# -------------------------------------------------------

def run():
    print("Building label → image map from annotations...")
    label_map = build_label_image_map(ANNOTATIONS_DIR)

    print("Loading Tier 1 queries from curated pool...")
    tier1_records = load_tier1(CURATED_PATH, limit=12)

    print("Building eval_queries.json...")
    eval_queries = build_eval_queries(tier1_records, label_map)

    print_summary(eval_queries, label_map)

    os.makedirs("outputs", exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(eval_queries, f, indent=2)

    print(f"\nSaved {len(eval_queries)} Tier 1 queries to {OUTPUT_PATH}")
    print("Next: manually add Tier 2 and Tier 3 queries with empty relevant_images lists")

if __name__ == "__main__":
    run()