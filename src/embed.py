#!/usr/bin/env python
# src/embed.py

import argparse
import os
import json
import glob
import torch
import open_clip
import numpy as np
import faiss
from PIL import Image

ANNOTATIONS_DIR = "data/raw/aircraft_fuselage_coco/annotations"
IMAGES_DIR = "data/raw/aircraft_fuselage_coco/images"
OUTPUT_DIR = "outputs/faiss"
FINETUNED_WEIGHTS = "outputs/clip_finetuned/best_model.pt"

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=["base", "finetuned"],
    required=True,
    help="Use base CLIP or fine-tuned CLIP weights"
)
args = parser.parse_args()

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Device: {device}")
print(f"Mode: {args.mode}\n")

print("Loading model...")
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", quick_gelu=True
)

if args.mode == "finetuned":
    print(f"Loading fine-tuned weights from {FINETUNED_WEIGHTS}")
    state_dict = torch.load(FINETUNED_WEIGHTS, map_location=device)
    model.load_state_dict(state_dict)
    print("Fine-tuned weights loaded")
else:
    print("Using base CLIP weights")

model = model.to(device)
model.eval()
print("Model loaded\n")

print("Loading all annotation records...")
records = []
for fpath in sorted(glob.glob(os.path.join(ANNOTATIONS_DIR, "*.json"))):
    with open(fpath) as f:
        data = json.load(f)
    for item in data:
        image_file = item["image"]
        for ann in item.get("annotations", []):
            records.append({
                "image": image_file,
                "label": ann["label"],
                "coords": ann["coordinates"]
            })

print(f"Loaded {len(records)} records\n")

print("Processing all records for embedding...")
embeddings = []
metadata = []
errors = 0

for i, record in enumerate(records):
    image_path = os.path.join(IMAGES_DIR, record["image"])
    
    if not os.path.exists(image_path):
        errors += 1
        continue
    
    try:
        coords = record["coords"]
        image = Image.open(image_path).convert("RGB")
        region = image.crop((
            int(coords["x"]),
            int(coords["y"]),
            int(coords["x"] + coords["width"]),
            int(coords["y"] + coords["height"])
        ))
        
        tensor = preprocess(region).unsqueeze(0).to(device)
        
        with torch.no_grad():
            embedding = model.encode_image(tensor)
            embedding = torch.nn.functional.normalize(embedding, dim=-1)
        
        embeddings.append(embedding.cpu().numpy())
        metadata.append({
            "image": record["image"],
            "label": record["label"],
            "coords": record["coords"]
        })
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(records)} records")
    
    except Exception as e:
        errors += 1
        if errors <= 5:
            print(f"  Error on record {i}: {e}")

print(f"Successfully embedded {len(embeddings)} records ({errors} errors)\n")

print("Building FAISS index...")
embeddings_array = np.vstack(embeddings).astype("float32")
print(f"Embeddings array shape: {embeddings_array.shape}")

dimension = embeddings_array.shape[1]
index = faiss.IndexFlatIP(dimension)

print(f"Adding {len(embeddings_array)} vectors to FAISS...")
index.add(embeddings_array)
print(f"FAISS index created with {index.ntotal} vectors")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Saving FAISS index...")
index_path = os.path.join(OUTPUT_DIR, f"{args.mode}_index.faiss")
faiss.write_index(index, index_path)
print(f"Index saved to {index_path}")

print("Saving metadata...")
metadata_path = os.path.join(OUTPUT_DIR, f"{args.mode}_metadata.json")
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"Metadata saved to {metadata_path}")

print("\n" + "="*60)
print(f"SUCCESS: {args.mode} FAISS index ready!")
