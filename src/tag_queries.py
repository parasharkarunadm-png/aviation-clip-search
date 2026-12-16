#!/usr/bin/env python
# src/tag_queries.py

import argparse
import json
import os
import torch
import open_clip
import faiss
from PIL import Image, ImageDraw

from finetune import (
    ANNOTATIONS_DIR,
    ENRICHED_PATH,
    load_coordinates,
    load_enriched,
    match_coordinates,
    split_by_image,
)

EVAL_QUERIES_PATH = "outputs/eval_queries.json"
FAISS_DIR = "outputs/faiss"
IMAGES_DIR = "data/raw/aircraft_fuselage_coco/images"
FINETUNED_WEIGHTS = "outputs/clip_finetuned/best_model.pt"
TAGGING_DIR = "outputs/tagging"
CROPS_DIR = os.path.join(TAGGING_DIR, "crops")
HTML_PATH = os.path.join(TAGGING_DIR, "tagger.html")

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"
CROP_PADDING = 64


# -------------------------------------------------------
# Step 1 — Load split pool, CLIP models, and FAISS indexes
# -------------------------------------------------------

def get_split_images(split_name):
    matched = match_coordinates(
        load_enriched(ENRICHED_PATH), load_coordinates(ANNOTATIONS_DIR)
    )
    _, val_recs, test_recs = split_by_image(matched)
    target = val_recs if split_name == "val" else test_recs
    return {r["image"] for r in target}


def load_clip_and_index(mode, device):
    model, _, _ = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED, quick_gelu=True
    )
    if mode == "finetuned":
        state_dict = torch.load(FINETUNED_WEIGHTS, map_location=device)
        model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    index = faiss.read_index(os.path.join(FAISS_DIR, f"{mode}_index.faiss"))
    with open(os.path.join(FAISS_DIR, f"{mode}_metadata.json")) as f:
        metadata = json.load(f)
    return model, index, metadata


def retrieve_top_unique(query_text, model, tokenizer, index, metadata, split_images, top_k, device):
    tokens = tokenizer([query_text]).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = torch.nn.functional.normalize(text_features, dim=-1)
    query_emb = text_features.cpu().numpy().astype("float32")

    scores, indices = index.search(query_emb, index.ntotal)
    results = []
    seen = set()
    for rank_idx, (score, idx) in enumerate(zip(scores[0], indices[0])):
        meta = metadata[idx]
        img = meta["image"]
        if img not in split_images or img in seen:
            continue
        seen.add(img)
        results.append({
            "image": img,
            "coords": meta["coords"],
            "score": float(score),
            "rank": len(results),
        })
        if len(results) == top_k:
            break
    return results


# -------------------------------------------------------
# Step 2 — Render padded defect crop with bounding box
# -------------------------------------------------------

def render_crop(image_file, coords):
    x = int(coords["x"])
    y = int(coords["y"])
    w = int(coords["width"])
    h = int(coords["height"])
    stem = os.path.splitext(image_file)[0]
    crop_name = f"{stem}_{x}_{y}_{w}_{h}.jpg"
    crop_path = os.path.join(CROPS_DIR, crop_name)

    if os.path.exists(crop_path):
        return os.path.join("crops", crop_name)

    src_path = os.path.join(IMAGES_DIR, image_file)
    with Image.open(src_path).convert("RGB") as img:
        img_w, img_h = img.size
        left = max(0, x - CROP_PADDING)
        top = max(0, y - CROP_PADDING)
        right = min(img_w, x + w + CROP_PADDING)
        bottom = min(img_h, y + h + CROP_PADDING)

        cropped = img.crop((left, top, right, bottom))
        draw = ImageDraw.Draw(cropped)
        box = (x - left, y - top, x - left + w, y - top + h)
        draw.rectangle(box, outline="#facc15", width=2)
        cropped.save(crop_path, quality=92)

    return os.path.join("crops", crop_name)


# -------------------------------------------------------
# Step 3 — Build pooled HTML contact sheet
# -------------------------------------------------------

def build_html(tasks):
    tasks_json = json.dumps(tasks).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>aviation-clip-search | Query Tagging</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 0; background: #111827; color: #f3f4f6; }}
    header {{ position: sticky; top: 0; z-index: 10; background: #1f2937; border-bottom: 1px solid #374151; padding: 14px 20px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }}
    .query-box {{ flex: 1 1 420px; }}
    .meta {{ font-size: 12px; color: #9ca3af; margin-bottom: 4px; }}
    .query-text {{ font-size: 18px; font-weight: 600; color: #f9fafb; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    button, select {{ background: #374151; color: #f9fafb; border: 1px solid #4b5563; border-radius: 6px; padding: 8px 12px; font-size: 13px; cursor: pointer; }}
    button:hover {{ background: #4b5563; }}
    button.primary {{ background: #2563eb; border-color: #3b82f6; }}
    button.primary:hover {{ background: #1d4ed8; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 14px; padding: 20px; }}
    .card {{ background: #1f2937; border: 2px solid #374151; border-radius: 8px; overflow: hidden; cursor: pointer; transition: border-color 0.12s, transform 0.12s; }}
    .card:hover {{ border-color: #6b7280; }}
    .card.selected {{ border-color: #22c55e; background: #14532d; }}
    .card img {{ width: 100%; height: 200px; object-fit: contain; background: #030712; display: block; }}
    .card-footer {{ padding: 8px 10px; display: flex; justify-content: space-between; align-items: center; font-size: 12px; }}
    .badge {{ display: none; color: #86efac; font-weight: 600; }}
    .card.selected .badge {{ display: inline; }}
  </style>
</head>
<body>
  <header>
    <div class="query-box">
      <div class="meta" id="queryMeta"></div>
      <div class="query-text" id="queryText"></div>
    </div>
    <div class="controls">
      <select id="querySelect"></select>
      <button id="prevBtn">Prev</button>
      <button id="nextBtn">Next</button>
      <button id="clearBtn">Clear Query</button>
      <button class="primary" id="exportBtn">Export Selections JSON</button>
    </div>
  </header>
  <main class="grid" id="grid"></main>
  <script>
    const TASKS = {tasks_json};
    const STORAGE_KEY = "aviation_clip_search_tags_v1";
    let state = JSON.parse(localStorage.getItem(STORAGE_KEY) || "null") || {{ selections: {{}}, reviewed: [] }};
    for (const t of TASKS) {{
      if (!(t.query_id in state.selections)) {{
        state.selections[t.query_id] = t.existing || [];
      }}
    }}
    let currentIdx = 0;

    function saveState() {{
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    }}

    function markReviewed(qid) {{
      if (!state.reviewed.includes(qid)) {{
        state.reviewed.push(qid);
      }}
    }}

    function renderSelect() {{
      const sel = document.getElementById("querySelect");
      sel.innerHTML = "";
      TASKS.forEach((t, i) => {{
        const count = (state.selections[t.query_id] || []).length;
        const done = state.reviewed.includes(t.query_id) ? "*" : "";
        const opt = document.createElement("option");
        opt.value = i;
        opt.textContent = `${{done}}${{t.query_id}} (T${{t.tier}}, ${{count}} picked)`;
        sel.appendChild(opt);
      }});
      sel.value = currentIdx;
    }}

    function render() {{
      const t = TASKS[currentIdx];
      markReviewed(t.query_id);
      saveState();

      const selected = new Set(state.selections[t.query_id] || []);
      document.getElementById("queryMeta").textContent =
        `${{t.query_id}} | Tier ${{t.tier}} | Pool: ${{t.candidates.length}} unique images | Selected: ${{selected.size}} | Reviewed: ${{state.reviewed.length}}/${{TASKS.length}}`;
      document.getElementById("queryText").textContent = t.query;

      const grid = document.getElementById("grid");
      grid.innerHTML = "";
      t.candidates.forEach((c) => {{
        const card = document.createElement("div");
        card.className = "card" + (selected.has(c.image) ? " selected" : "");
        card.innerHTML = `
          <img src="${{c.crop}}" alt="${{c.image}}" loading="lazy" />
          <div class="card-footer">
            <span>${{c.image}}</span>
            <span class="badge">MATCH</span>
          </div>`;
        card.addEventListener("click", () => {{
          if (selected.has(c.image)) selected.delete(c.image);
          else selected.add(c.image);
          state.selections[t.query_id] = Array.from(selected).sort();
          saveState();
          render();
        }});
        grid.appendChild(card);
      }});
      renderSelect();
    }}

    document.getElementById("querySelect").addEventListener("change", (e) => {{
      currentIdx = Number(e.target.value);
      render();
    }});
    document.getElementById("prevBtn").addEventListener("click", () => {{
      currentIdx = (currentIdx - 1 + TASKS.length) % TASKS.length;
      render();
    }});
    document.getElementById("nextBtn").addEventListener("click", () => {{
      currentIdx = (currentIdx + 1) % TASKS.length;
      render();
    }});
    document.getElementById("clearBtn").addEventListener("click", () => {{
      const qid = TASKS[currentIdx].query_id;
      state.selections[qid] = [];
      saveState();
      render();
    }});
    document.getElementById("exportBtn").addEventListener("click", () => {{
      const payload = JSON.stringify(state, null, 2);
      const blob = new Blob([payload], {{ type: "application/json" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "tag_selections.json";
      a.click();
      URL.revokeObjectURL(url);
    }});
    document.addEventListener("keydown", (e) => {{
      if (e.key === "ArrowRight") document.getElementById("nextBtn").click();
      if (e.key === "ArrowLeft") document.getElementById("prevBtn").click();
    }});

    render();
  </script>
</body>
</html>
"""


def generate_tagger(split_name, tiers, top_k):
    os.makedirs(CROPS_DIR, exist_ok=True)
    split_images = get_split_images(split_name)

    with open(EVAL_QUERIES_PATH) as f:
        eval_queries = json.load(f)
    target_queries = [q for q in eval_queries if q["tier"] in tiers]

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)

    # Run one model/index at a time to avoid macOS OpenMP/memory contention
    base_model, base_idx, base_meta = load_clip_and_index("base", device)
    base_hits_by_qid = {
        q["query_id"]: retrieve_top_unique(
            q["query"], base_model, tokenizer, base_idx, base_meta, split_images, top_k, device
        )
        for q in target_queries
    }
    del base_model, base_idx, base_meta

    ft_model, ft_idx, ft_meta = load_clip_and_index("finetuned", device)
    ft_hits_by_qid = {
        q["query_id"]: retrieve_top_unique(
            q["query"], ft_model, tokenizer, ft_idx, ft_meta, split_images, top_k, device
        )
        for q in target_queries
    }
    del ft_model, ft_idx, ft_meta

    tasks = []
    for q in target_queries:
        qid = q["query_id"]
        base_hits = base_hits_by_qid[qid]
        ft_hits = ft_hits_by_qid[qid]

        # Keep one crop per unique image; tie-break by better rank then score
        pooled = {}
        for hit in base_hits + ft_hits:
            img = hit["image"]
            prev = pooled.get(img)
            if prev is None or (hit["rank"], -hit["score"]) < (prev["rank"], -prev["score"]):
                pooled[img] = hit

        # Sort by filename so model ranking order is hidden from the tagger
        candidates = []
        for img in sorted(pooled.keys()):
            crop_rel = render_crop(img, pooled[img]["coords"])
            candidates.append({"image": img, "crop": crop_rel})

        tasks.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "tier": q["tier"],
            "existing": sorted(set(q.get("relevant_images", []))),
            "candidates": candidates,
        })

    with open(HTML_PATH, "w") as f:
        f.write(build_html(tasks))

    print(f"Generated {HTML_PATH} for {len(tasks)} queries (split={split_name}, top_k={top_k} per model)")


# -------------------------------------------------------
# Step 4 — Apply exported selections back to eval_queries.json
# -------------------------------------------------------

def apply_selections(selections_path):
    with open(selections_path) as f:
        data = json.load(f)

    selections = data.get("selections", data)
    reviewed = set(data.get("reviewed", selections.keys())) if isinstance(data, dict) else set()

    with open(EVAL_QUERIES_PATH) as f:
        eval_queries = json.load(f)

    updated = 0
    for q in eval_queries:
        qid = q["query_id"]
        if qid not in reviewed and qid not in selections:
            continue
        if qid in reviewed or selections.get(qid):
            q["relevant_images"] = sorted(set(selections.get(qid, [])))
            q["ground_truth_method"] = "manual"
            updated += 1

    with open(EVAL_QUERIES_PATH, "w") as f:
        json.dump(eval_queries, f, indent=2)

    print(f"Updated {updated} queries in {EVAL_QUERIES_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Held-out split to pool")
    parser.add_argument("--tiers", type=int, nargs="+", default=[2, 3], help="Query tiers to include")
    parser.add_argument("--top_k", type=int, default=20, help="Unique images per model per query")
    parser.add_argument("--apply", type=str, default=None, help="Path to exported tag_selections.json")
    args = parser.parse_args()

    if args.apply:
        apply_selections(args.apply)
    else:
        generate_tagger(args.split, args.tiers, args.top_k)
