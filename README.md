# aviation-clip-search

A multimodal RAG (Retrieval-Augmented Generation) system for aircraft maintenance image search using CLIP fine-tuned on aviation domain data. Search a corpus of aircraft images using natural language text queries.

---

## Motivation

Public aviation maintenance datasets contain rich visual information — defect types, surface conditions, component states — but retrieval is typically keyword or metadata-driven. This project explores whether a fine-tuned CLIP model, trained on LLM-enriched image descriptions, can enable semantic text-to-image search over aircraft imagery. The long-term goal is a foundation for aircraft parts and component retrieval from simple natural language queries.

---

## Architecture

The pipeline runs in two stages:

**Stage 1 — Data Enrichment**
Each labeled image and its defect category are passed to a vision-capable LLM to auto-generate a rich natural language description. A bare label like `corrosion` becomes a structured description capturing surface characteristics, location, lighting conditions, and visual appearance. These image-description pairs form the CLIP fine-tuning dataset.

**Stage 2 — Multimodal RAG**
CLIP (ViT-B/32 via `open-clip-torch`) is fine-tuned on the enriched pairs using contrastive loss. All images are embedded using the fine-tuned image encoder and stored in a local FAISS vector index. At query time, a text query is embedded using the fine-tuned text encoder and retrieved against the index by cosine similarity.

```
Raw Image + Defect Label
        │
        ▼
  Vision LLM (description generation)
        │
        ▼
  Image–Text Pairs (fine-tuning dataset)
        │
        ▼
  CLIP Fine-tuning (contrastive loss, ViT-B/32)
        │
        ▼
  FAISS Vector Index (image embeddings)
        │
        ▼
  Text Query → Embedding → Top-K Image Retrieval
```

---

## Dataset

**Primary:** [Aircraft Fuselage Defect Detection Dataset (IEEE DataPort)](https://ieee-dataport.org/documents/aircraftfuselagedet2023-aircraft-fuselage-defect-detection-dataset)
- 5,601 total images across 4 defect categories
- 400 labeled images (COCO, VOC, and YOLO annotation formats provided)
- Remaining images unlabeled — candidate for semi-supervised expansion in a second pass

The dataset captures fuselage surface defects photographed under varying lighting conditions, making it representative of real maintenance environment imagery.

---

## Project Structure

```
aviation-clip-search/
├── data/
│   └── raw/                   # IEEE dataset (not committed)
│       ├── aircraft_fuselage_coco/
│       ├── aircraft_fuselage_voc/
│       ├── aircraft_fuselage_yolo/
│       └── unlabel_aircraft_fuselage/
├── notebooks/
│   └── 01_explore.ipynb       # dataset inspection and EDA
├── src/
│   ├── enrich.py              # LLM description generation pipeline
│   ├── finetune.py            # CLIP fine-tuning with contrastive loss
│   ├── embed.py               # image embedding + FAISS index construction
│   └── query.py               # text query → retrieval interface
├── outputs/
│   └── embeddings/            # saved FAISS index and metadata
├── requirements.txt
└── README.md
```

---

## Setup

**Requirements:** Python 3.10+, Mac with 16GB RAM (Apple Silicon recommended)

```bash
# Clone and enter repo
git clone https://github.com/your-username/aviation-clip-search.git
cd aviation-clip-search

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install torch torchvision
pip install open-clip-torch
pip install transformers accelerate
pip install faiss-cpu chromadb
pip install Pillow numpy pandas tqdm
pip install ipykernel jupyter
```

**Verify MPS (Apple Silicon GPU) availability:**
```python
import torch
print(torch.backends.mps.is_available())  # True on M-series Mac
```

---

## Phases

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Dataset inspection — COCO annotation parsing, label inventory | 🔲 |
| 2 | LLM enrichment — auto-generate text descriptions per image | 🔲 |
| 3 | CLIP fine-tuning — contrastive training on enriched pairs | 🔲 |
| 4 | Vector store — embed all images, build FAISS index | 🔲 |
| 5 | Retrieval evaluation — base CLIP vs fine-tuned CLIP comparison | 🔲 |

---

## Key Design Decisions

**`open-clip-torch` over OpenAI CLIP** — The LAION-maintained fork is actively developed, supports fine-tuning out of the box, and uses the same pretrained ViT-B/32 weights. OpenAI's original CLIP library is largely unmaintained.

**COCO format as working annotation format** — COCO's JSON structure is the most straightforward to parse programmatically for extracting image-label mappings.

**LLM-generated descriptions over raw labels** — Bare defect category labels are too sparse for meaningful CLIP training. LLM-enriched descriptions introduce domain vocabulary, visual context, and spatial information that improves the quality of the text embedding space.

**FAISS-cpu for local vector store** — Sufficient for this dataset size, no GPU build required, runs natively on Mac.

---

## Roadmap

- Semi-supervised label expansion using pseudo-labels from fine-tuned model on unlabeled images
- Extend to aircraft hardware and components imagery for parts retrieval use case
- Evaluate alternative backbones (CLIP ViT-L/14, Gemma 4 multimodal) as dataset grows
- REST API wrapper around the retrieval interface for integration with maintenance tools

---

## Notes

Raw dataset files are not committed to this repository. Download from IEEE DataPort and place under `data/raw/` following the structure above.
