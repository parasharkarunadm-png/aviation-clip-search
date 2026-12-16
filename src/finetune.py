# src/finetune.py

import json
import os
from collections import defaultdict
import torch
import open_clip
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Paths
ENRICHED_PATH = "outputs/enriched_descriptions.json"
ANNOTATIONS_DIR = "data/raw/aircraft_fuselage_coco/annotations"
IMAGES_DIR = "data/raw/aircraft_fuselage_coco/images"
OUTPUT_DIR = "outputs/clip_finetuned"

# Hyperparameters
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-5
WARMUP_STEPS = 50
TEMPERATURE = 0.07
VAL_SPLIT = 0.2
TEST_SPLIT = 0.2
RANDOM_SEED = 42
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"

# -------------------------------------------------------
# Step 1 — Load and clean enriched descriptions
# -------------------------------------------------------

def is_clean(text):
    # Flag descriptions with high proportion of non-ASCII characters
    non_ascii = sum(1 for c in text if ord(c) > 127)
    return (non_ascii / max(len(text), 1)) < 0.02

def load_enriched(path):
    with open(path) as f:
        records = json.load(f)

    cleaned = [r for r in records if is_clean(r["description"])]
    dropped = len(records) - len(cleaned)
    print(f"Loaded {len(records)} records — dropped {dropped} with garbled text")
    return cleaned

# -------------------------------------------------------
# Step 2 — Match records back to bounding box coordinates
# -------------------------------------------------------

def load_coordinates(annotations_dir):
    """
    Returns a dict keyed by image filename,
    value is list of annotation dicts in original order.
    """
    coord_map = {}
    for fname in sorted(os.listdir(annotations_dir)):
        if not fname.endswith(".json"):
            continue
        with open(os.path.join(annotations_dir, fname)) as f:
            data = json.load(f)
        for item in data:
            image_file = item["image"]
            coord_map[image_file] = item.get("annotations", [])
    return coord_map

def match_coordinates(records, coord_map):
    """
    Match each enriched record to its bounding box.
    Uses image filename + label + position order for matching.
    """
    matched = []
    # Track position index per image+label combination
    seen = {}

    for record in records:
        image_file = record["image"]
        label = record["label"]
        key = f"{image_file}_{label}"

        idx = seen.get(key, 0)
        seen[key] = idx + 1

        annotations = coord_map.get(image_file, [])
        label_anns = [a for a in annotations if a["label"] == label]

        if idx >= len(label_anns):
            continue  # No matching annotation found, skip

        coords = label_anns[idx]["coordinates"]
        matched.append({
            "image": image_file,
            "label": label,
            "description": record["description"],
            "coords": coords
        })

    print(f"Matched {len(matched)} records to bounding box coordinates")
    return matched

def split_by_image(records, val_split=VAL_SPLIT, test_split=TEST_SPLIT, seed=RANDOM_SEED):
    """
    Split records into train, val, and test sets at the image level,
    stratified by each image's primary defect label.
    """
    if val_split + test_split >= 1.0:
        raise ValueError("val_split + test_split must be less than 1.0")

    by_image = defaultdict(list)
    for r in records:
        by_image[r["image"]].append(r)

    images = sorted(by_image.keys())
    strata = [sorted({r["label"] for r in by_image[img]})[0] for img in images]

    train_val_imgs, test_imgs = train_test_split(
        images, test_size=test_split, random_state=seed, stratify=strata
    )
    tv_strata = [sorted({r["label"] for r in by_image[img]})[0] for img in train_val_imgs]
    val_ratio = val_split / (1.0 - test_split)
    train_imgs, val_imgs = train_test_split(
        train_val_imgs, test_size=val_ratio, random_state=seed, stratify=tv_strata
    )

    train_set, val_set, test_set = set(train_imgs), set(val_imgs), set(test_imgs)
    train_records = [r for r in records if r["image"] in train_set]
    val_records = [r for r in records if r["image"] in val_set]
    test_records = [r for r in records if r["image"] in test_set]
    return train_records, val_records, test_records

# -------------------------------------------------------
# Step 3 — Dataset
# -------------------------------------------------------

class DefectCLIPDataset(Dataset):
    def __init__(self, records, preprocess):
        self.records = records
        self.preprocess = preprocess

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = os.path.join(IMAGES_DIR, record["image"])
        coords = record["coords"]

        image = Image.open(image_path).convert("RGB")
        region = image.crop((
            int(coords["x"]),
            int(coords["y"]),
            int(coords["x"] + coords["width"]),
            int(coords["y"] + coords["height"])
        ))

        image_tensor = self.preprocess(region)
        return image_tensor, record["description"]

# -------------------------------------------------------
# Step 4 — Contrastive loss
# -------------------------------------------------------

def contrastive_loss(image_features, text_features, temperature):
    image_features = torch.nn.functional.normalize(image_features, dim=-1)
    text_features = torch.nn.functional.normalize(text_features, dim=-1)

    logits = (image_features @ text_features.T) / temperature
    labels = torch.arange(len(logits), device=logits.device)

    loss_i = torch.nn.functional.cross_entropy(logits, labels)
    loss_t = torch.nn.functional.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2

# -------------------------------------------------------
# Step 5 — Training loop
# -------------------------------------------------------

def train():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load CLIP
    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED, quick_gelu=True
    )
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    model = model.to(device)

    # Load and prepare data
    records = load_enriched(ENRICHED_PATH)
    coord_map = load_coordinates(ANNOTATIONS_DIR)
    matched = match_coordinates(records, coord_map)

    train_records, val_records, test_records = split_by_image(matched)
    print(
        f"Train: {len(train_records)} ({len({r['image'] for r in train_records})} imgs) | "
        f"Val: {len(val_records)} ({len({r['image'] for r in val_records})} imgs) | "
        f"Test: {len(test_records)} ({len({r['image'] for r in test_records})} imgs)"
    )

    train_dataset = DefectCLIPDataset(train_records, preprocess)
    val_dataset = DefectCLIPDataset(val_records, preprocess)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, total_iters=WARMUP_STEPS
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(EPOCHS):
        # Training
        model.train()
        train_loss = 0.0

        for images, texts in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [train]"):
            images = images.to(device)
            tokens = tokenizer(texts).to(device)

            image_features = model.encode_image(images)
            text_features = model.encode_text(tokens)

            loss = contrastive_loss(image_features, text_features, TEMPERATURE)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for images, texts in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [val]"):
                images = images.to(device)
                tokens = tokenizer(texts).to(device)

                image_features = model.encode_image(images)
                text_features = model.encode_text(tokens)

                loss = contrastive_loss(image_features, text_features, TEMPERATURE)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch+1} — Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))
            print(f"  → Best model saved at epoch {epoch+1}")

    # Save final model
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "final_model.pt"))
    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")

if __name__ == "__main__":
    train()