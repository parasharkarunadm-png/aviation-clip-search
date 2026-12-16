#!/usr/bin/env python
# src/query.py

import argparse
import json
import os
from collections import defaultdict
import torch
import open_clip
import numpy as np
import faiss

FAISS_DIR = "outputs/faiss"
EVAL_QUERIES_PATH = "outputs/eval_queries.json"
RESULTS_DIR = "outputs/eval_results"
FINETUNED_WEIGHTS = "outputs/clip_finetuned/best_model.pt"

# -------------------------------------------------------
# Step 1 — Argument parsing
# -------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["base", "finetuned"], required=True)
parser.add_argument("--query", type=str, default=None, help="Single text query")
parser.add_argument("--evaluate", action="store_true", help="Run full evaluation on eval_queries.json")
parser.add_argument("--split", choices=["all", "val", "test"], default="all", help="Image split pool to search")
parser.add_argument("--val_only", action="store_true", help="Deprecated alias for --split val")
parser.add_argument("--top_k", type=int, default=20, help="Number of results to return")
args = parser.parse_args()

# -------------------------------------------------------
# Step 2 — Load model
# -------------------------------------------------------

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device} | Mode: {args.mode}\n")

print("Loading CLIP model...")
model, _, _ = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", quick_gelu=True
)
tokenizer = open_clip.get_tokenizer("ViT-B-32")

if args.mode == "finetuned":
    state_dict = torch.load(FINETUNED_WEIGHTS, map_location=device)
    model.load_state_dict(state_dict)
    print("Fine-tuned weights loaded")
else:
    print("Using base CLIP weights")

model = model.to(device)
model.eval()

# -------------------------------------------------------
# Step 3 — Load FAISS index and metadata
# -------------------------------------------------------

index_path = os.path.join(FAISS_DIR, f"{args.mode}_index.faiss")
metadata_path = os.path.join(FAISS_DIR, f"{args.mode}_metadata.json")

index = faiss.read_index(index_path)
with open(metadata_path) as f:
    metadata = json.load(f)

print(f"FAISS index loaded — {index.ntotal} vectors\n")
def build_split_pool(split_name):
    if split_name == "all":
        return None
    from finetune import (load_enriched, load_coordinates, match_coordinates,
                          split_by_image, ENRICHED_PATH, ANNOTATIONS_DIR)
    matched = match_coordinates(load_enriched(ENRICHED_PATH), load_coordinates(ANNOTATIONS_DIR))
    _, val_recs, test_recs = split_by_image(matched)
    target_recs = val_recs if split_name == "val" else test_recs
    images = {r["image"] for r in target_recs}
    print(f"Split pool ({split_name}): {len(images)} images, {len(target_recs)} matched regions\n")
    return images

active_split = "val" if (args.split == "all" and args.val_only) else args.split
split_images = build_split_pool(active_split)

# -------------------------------------------------------
# Step 4 — Embed query text
# -------------------------------------------------------

def embed_query(query_text):
    tokens = tokenizer([query_text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
    return text_features.cpu().numpy().astype("float32")

# -------------------------------------------------------
# Step 5 — Retrieve top-k results
# -------------------------------------------------------

def retrieve(query_text, top_k):
    query_embedding = embed_query(query_text)
    scores, indices = index.search(query_embedding, index.ntotal)  # search everything, filter below

    results = []
    seen_images = set()
    for score, idx in zip(scores[0], indices[0]):
        meta = metadata[idx]
        if split_images is not None and meta["image"] not in split_images:
            continue
        if meta["image"] in seen_images:
            continue  # keep only the best-scoring region per image
        seen_images.add(meta["image"])
        results.append({"image": meta["image"], "label": meta["label"], "score": float(score)})
        if len(results) == top_k:
            break
    return results
# -------------------------------------------------------
# Step 6 — Compute metrics
# -------------------------------------------------------

def precision_at_k(retrieved, relevant, k):
    retrieved_k = [r["image"] for r in retrieved[:k]]
    hits = sum(1 for img in retrieved_k if img in relevant)
    return hits / k

def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    retrieved_k = [r["image"] for r in retrieved[:k]]
    hits = sum(1 for img in retrieved_k if img in relevant)
    return hits / len(relevant)

def mean_reciprocal_rank(retrieved, relevant):
    for i, r in enumerate(retrieved):
        if r["image"] in relevant:
            return 1.0 / (i + 1)
    return 0.0

# -------------------------------------------------------
# Step 7 — Single query mode
# -------------------------------------------------------

def run_single_query():
    print(f"Query: {args.query}")
    print(f"Top {args.top_k} results:\n")
    results = retrieve(args.query, args.top_k)
    for i, r in enumerate(results):
        print(f"  {i+1:2}. {r['image']} | {r['label']} | score: {r['score']:.4f}")

# -------------------------------------------------------
# Step 8 — Full evaluation mode
# -------------------------------------------------------

def bootstrap_ci(values, n_boot=2000, seed=42):
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        m = float(np.mean(arr))
        return m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def format_metrics_line(label, metrics):
    ps = [m[0] for m in metrics]
    rs = [m[1] for m in metrics]
    ms = [m[2] for m in metrics]
    p_lo, p_hi = bootstrap_ci(ps)
    r_lo, r_hi = bootstrap_ci(rs)
    m_lo, m_hi = bootstrap_ci(ms)
    return (
        f"  {label} ({len(metrics)} queries) | "
        f"P@10: {np.mean(ps):.3f} [{p_lo:.3f}, {p_hi:.3f}] | "
        f"R@10: {np.mean(rs):.3f} [{r_lo:.3f}, {r_hi:.3f}] | "
        f"MRR: {np.mean(ms):.3f} [{m_lo:.3f}, {m_hi:.3f}]"
    )


def run_evaluation():
    with open(EVAL_QUERIES_PATH) as f:
        eval_queries = json.load(f)

    # Only evaluate queries with populated ground truth
    queries_to_eval = [q for q in eval_queries if q["relevant_images"]]
    skipped = len(eval_queries) - len(queries_to_eval)

    print(f"Evaluating {len(queries_to_eval)} queries | Skipping {skipped} with empty ground truth\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []
    tier_metrics = {1: [], 2: [], 3: []}
    label_metrics = defaultdict(list)

    for q in queries_to_eval:
        query_text = q["query"]
        relevant = set(q["relevant_images"])
        if split_images is not None:
            relevant &= split_images   # ground truth must match the searchable pool
        if not relevant:
            continue
        tier = q["tier"]

        retrieved = retrieve(query_text, args.top_k)

        p10 = precision_at_k(retrieved, relevant, 10)
        r10 = recall_at_k(retrieved, relevant, 10)
        mrr = mean_reciprocal_rank(retrieved, relevant)

        result = {
            "query_id": q["query_id"],
            "query": query_text,
            "tier": tier,
            "label": q["label"],
            "precision@10": round(p10, 4),
            "recall@10": round(r10, 4),
            "mrr": round(mrr, 4),
            "retrieved": [r["image"] for r in retrieved[:10]]
        }
        all_results.append(result)
        tier_metrics[tier].append((p10, r10, mrr))
        label_metrics[q["label"]].append((p10, r10, mrr))

        print(f"[{q['query_id']}] T{tier} | {q['label']:15} | P@10: {p10:.3f} | R@10: {r10:.3f} | MRR: {mrr:.3f} | {query_text[:50]}")

    # Summary by tier
    print("\n--- Summary by Tier (95% bootstrap CI) ---")
    for tier, metrics in tier_metrics.items():
        if metrics:
            print(format_metrics_line(f"Tier {tier}", metrics))

    # Summary by label
    print("\n--- Summary by Label (95% bootstrap CI) ---")
    for lbl in sorted(label_metrics):
        print(format_metrics_line(f"{lbl:13}", label_metrics[lbl]))

    # Overall summary
    overall = [(r["precision@10"], r["recall@10"], r["mrr"]) for r in all_results]
    print("\n--- Overall (95% bootstrap CI) ---")
    print(format_metrics_line("Overall", overall))

    # Save results
    results_path = os.path.join(RESULTS_DIR, f"{args.mode}_{active_split}_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

# -------------------------------------------------------
# Main
# -------------------------------------------------------

if args.evaluate:
    run_evaluation()
elif args.query:
    run_single_query()
else:
    print("Provide either --query 'your query here' or --evaluate flag")