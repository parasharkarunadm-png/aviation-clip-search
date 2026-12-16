# src/generate_queries.py

import json
import os
from numpy import record
import torch
from tqdm import tqdm
from model import processor, model

# Paths
ENRICHED_PATH = "outputs/enriched_descriptions.json"
OUTPUT_PATH = "outputs/candidate_queries.json"

# Generation settings
QUERIES_PER_DESCRIPTION = 3
MAX_NEW_TOKENS = 150

DEFECT_LABELS = {"scratch", "rust", "paint_peel", "rivet_damage"}

# -------------------------------------------------------
# Step 1 — Build prompt
# -------------------------------------------------------

def build_prompt(description):
    return (
        f"You are an aircraft maintenance technician searching a visual database. "
        f"Given the following defect description, generate {QUERIES_PER_DESCRIPTION} "
        f"different short search queries a technician might type to find this image. "
        f"Queries should vary in specificity and vocabulary. "
        f"Return only the queries as a numbered list, nothing else.\n\n"
        f"Description: {description}"
    )

# -------------------------------------------------------
# Step 2 — Generate queries from description
# -------------------------------------------------------

def generate_queries(description):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_prompt(description)}
            ]
        }
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True
    ).to("mps")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.5
        )

    input_len = inputs["input_ids"].shape[-1]
    raw = processor.decode(output[0][input_len:], skip_special_tokens=True)
    return parse_queries(raw)

# -------------------------------------------------------
# Step 3 — Parse numbered list output
# -------------------------------------------------------

def parse_queries(raw_text):
    queries = []
    for line in raw_text.strip().split("\n"):
        line = line.strip()
        # Strip leading numbering like "1.", "1)", "1:"
        if line and line[0].isdigit():
            line = line.lstrip("0123456789").lstrip(".):- ").strip()
        if line:
            queries.append(line)
    return queries[:QUERIES_PER_DESCRIPTION]

# -------------------------------------------------------
# Step 4 — Auto-assign tier
# -------------------------------------------------------

def assign_tier(query):
    query_lower = query.lower()
    # Tier 1 — contains defect label word directly
    for label in DEFECT_LABELS:
        if label.replace("_", " ") in query_lower or label in query_lower:
            return 1
    # Tier 3 — ambiguous, contains generic surface/damage terms without specifics
    ambiguous_terms = ["discoloration", "damage", "surface", "material removal", "structural"]
    if any(term in query_lower for term in ambiguous_terms):
        return 3
    # Tier 2 — visual characteristic, specific but no label word
    return 2

# -------------------------------------------------------
# Step 5 — Main run
# -------------------------------------------------------

def run_query_generation():
    with open(ENRICHED_PATH) as f:
        records = json.load(f)

    results = []
    os.makedirs("outputs", exist_ok=True)

    for record in tqdm(records, desc="Generating queries"):
    # for record in tqdm(records[:5], desc="Generating queries"):
        description = record["description"]
        image = record["image"]
        label = record["label"]

        try:
            queries = generate_queries(description)

            for query in queries:
                tier = assign_tier(query)
                results.append({
                    "source_image": image,
                    "label": label,
                    "tier": tier,
                    "query": query
                })

            # Checkpoint save after each record
            with open(OUTPUT_PATH, "w") as f:
                json.dump(results, f, indent=2)

        except Exception as e:
            print(f"Error on {image} | {label}: {e}, skipping")
            continue

    print(f"\nDone. {len(results)} candidate queries saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    run_query_generation()