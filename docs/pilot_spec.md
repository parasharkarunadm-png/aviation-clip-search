# Pilot Proposal & Data Specification: Internal Defect Search

## 1. Purpose

Validate text-to-image search on internal aircraft maintenance photos (`crack`, `dent`, `chip`) using the same end-to-end pipeline proven on public fuselage data, before scaling to the full image store.

## 2. Director Storyline & Scope

1. **Need:** Technicians want to search by visual appearance (for example, "hairline crack near fastener") rather than relying only on metadata tags.
2. **Approach:** Pair cropped defect regions with technical visual descriptions from a vision-language model, fine-tune CLIP (`ViT-B/32`), and index region embeddings in FAISS.
3. **Public PoC Evidence (disjoint 78-image test split, 39 scored queries):**
   - **Label-style queries (Tier 1, 12 queries):** Fine-tuning improved `P@10` from `0.350` to `0.800` and `MRR` from `0.576` to `0.903`.
   - **Visual-wording & ambiguous queries (Tiers 2–3, 27 queries):** Fine-tuned CLIP did not outperform base CLIP (`Tier 2 P@10: 0.167 -> 0.153`, `MRR: 0.433 -> 0.249`; `Tier 3 P@10: 0.108 -> 0.117`, `MRR: 0.181 -> 0.265`).
   - **Why that matters for the pilot:** Supplying the class label in the local VLM prompt plus training all CLIP weights on 367 long descriptions taught a shortcut to the 4 label words while narrowing general visual terms (`oxidation`, `corrosion`). In the pilot, descriptions should avoid label-priming and stay concise (under CLIP's 77-token limit), using an approved internal VLM endpoint.
4. **Pilot Scope:**
   - Target classes: `crack`, `dent`, `chip`.
   - Image count: `[TBD by owner — recommended minimum below]`.
   - Timeline: `[TBD by owner]`.
   - Success criterion: Compare `base` vs. `finetuned` CLIP on a strict image-level test split across all three query tiers (`P@10`, `R@10`, `MRR`, with 95% bootstrap confidence intervals).

## 3. Data & Labeling Requirements

### Volume Recommendations (60 / 20 / 20 Image-Level Split)

To ensure `P@10` is uncapped (`>= 15` test images per class) and avoid overfitting on small batches:

| Class | Minimum Viable (Pilot) | Recommended Target | Resulting Test Pool (20%) |
|-------|------------------------|--------------------|---------------------------|
| `crack` | 75 images | 100+ images | 15–20+ images |
| `dent` | 75 images | 100+ images | 15–20+ images |
| `chip` | 75 images | 100+ images | 15–20+ images |
| **Total** | **225 images** | **300+ images** | **45–60+ images** |

- Include variation across lighting, angles, paint colors, and aircraft components (skin, panels, fastener lines, edges).
- Ensure no duplicate or near-duplicate burst frames appear across `train`, `val`, and `test`.

### Annotation Format (COCO-Style Per-Image JSON)

Matches the format expected by `src/enrich.py`, `src/finetune.py`, and `src/embed.py`:

```json
[
  {
    "image": "001.jpg",
    "annotations": [
      {
        "label": "crack",
        "coordinates": {
          "x": 312.0,
          "y": 420.0,
          "width": 96.0,
          "height": 64.0
        }
      }
    ]
  }
]
```

- Allowed `label` values: `crack`, `dent`, `chip`.
- Bounding boxes should tightly enclose the defect without cutting off immediate structural context (fastener head, panel seam).

## 4. Internal Enrichment Endpoint Configuration

`src/enrich.py` supports `--backend endpoint` (OpenAI-compatible Chat Completions vision API) so the 7-hour local Gemma run can be replaced without changing downstream training or indexing:

```bash
export ENRICH_ENDPOINT_URL="https://approved-internal-endpoint/v1/chat/completions"
export ENRICH_MODEL="approved-vision-model-id"
export ENRICH_API_KEY="your-token"

python src/enrich.py --backend endpoint --output outputs/pilot/enriched_descriptions.json
```

Keep all internal images, annotations, and generated pilot descriptions in gitignored paths (`data/pilot/`, `outputs/pilot/`) so proprietary data never enters the public repository.

## 5. Three-Tier Pilot Query Template (`crack`, `dent`, `chip`)

Aim for 12–15 queries per tier (balanced across all three classes), scored on the held-out image-level test split:

- **Tier 1 (Explicit defect label — label-based ground truth):**
  - `"hairline crack along fuselage rivet line"` (`crack`)
  - `"shallow circular dent on aluminum skin panel"` (`dent`)
  - `"paint and primer chip near panel edge"` (`chip`)
- **Tier 2 (Visual wording without label word — manual pooled ground truth):**
  - `"dark jagged fracture line radiating from fastener hole"` (`crack`)
  - `"smooth concave surface depression reflecting overhead light"` (`dent`)
  - `"small missing coating flake exposing bare metal substrate"` (`chip`)
- **Tier 3 (Ambiguous / multi-cue wording — manual pooled ground truth):**
  - `"impact mark with surrounding coating disturbance"` (`dent` / `chip`)
  - `"linear surface separation near structural seam"` (`crack`)
  - `"localized edge damage on painted access panel"` (`chip` / `dent`)

## 6. Key Risks & Mitigations

- **Data approval & isolation:** Keep internal images and pilot outputs outside tracked git paths; run enrichment only against an approved internal endpoint.
- **Labeling effort:** Bounding boxes are only required for the pilot set (~225–300 images), and Tier 2/3 ground truth uses pooled top-k contact sheets (`src/tag_queries.py`).
- **Domain vocabulary forgetting:** Watch Tier 2/3 vs. Tier 1 separately; if Tier 1 rises while Tier 2 drops, drop the explicit label hint from the enrichment prompt, shorten descriptions to fit CLIP's 77-token window, or lower the learning rate / freeze early layers.
