# aviation-clip-search - Working Log

Reproducibility log for the aviation CLIP multimodal search project. Updated at each confirmed milestone. Code lives in the scripts named below; this file records what was run, the key settings, and what did not work.

---

## Environment

| Item | Detail |
|------|--------|
| OS | macOS, Apple Silicon, 16GB unified memory |
| Python | 3.11 (venv). 3.9 fails: `safetensors>=0.8.0` has no 3.9 wheels |
| IDE | VS Code |
| Compute | MPS (Metal) for Gemma and CLIP training; CPU fallback not needed |

## Setup

1. `python3.11 -m venv venv` then `source venv/bin/activate`
2. `pip install -r requirements.txt`
3. `huggingface-cli login` with a read-only token (needed to download Gemma 4 E2B)
4. Check `torch.backends.mps.is_available()` returns True

Notes:
- `open-clip-torch` is pinned to 3.x. The main branch changed its training stack.
- Use `faiss-cpu`. The GPU build is not supported on macOS.
- `bitsandbytes` 4-bit loading needs CUDA and does not work on MPS.
- The Hugging Face token file (`hf key`) is gitignored. Never commit it.
- Imports between scripts inside `src/` use `from model import ...`. Run scripts from the project root, for example `python src/query.py`.

## Dataset

| Property | Detail |
|----------|--------|
| Source | IEEE DataPort, Aircraft Fuselage Defect Detection Dataset |
| Labeled images | 389 (COCO and VOC copies are identical; the YOLO folder is incomplete) |
| Annotated regions | 630 (one image can have several defects) |
| Unlabeled images | 5,212 (not used yet) |
| Classes | paint_peel, rivet_damage, rust, scratch |
| Image size | 1120 x 960 |
| Working format | COCO folder: one JSON per image with label and bounding box (x, y, width, height) |

---

## Milestone 1 - Gemma 4 E2B runs locally

Script: `src/model.py` (sanity check in `sanity_check_model.py`, now commented out)

| Setting | Value | Reason |
|---------|-------|--------|
| `dtype` | bfloat16 | Halves memory versus float32 |
| `device_map` | "mps" | "auto" offloaded layers to disk and slowed inference |
| `use_fast` | True | `backend="torchvision"` is not supported by the Gemma 4 video processor, so the harmless warning stays |

What did not work: bitsandbytes 4-bit (CUDA only), `device_map="auto"` (disk offload), Python 3.9, passing raw text with `processor(...)` (the model echoed the prompt). Use `apply_chat_template` and decode only the new tokens.

## Milestone 2 - LLM enrichment (630 descriptions)

Script: `src/enrich.py --backend local|endpoint` -> `outputs/enriched_descriptions.json`

| Decision | Detail |
|----------|--------|
| Input | Cropped defect region, label, and quadrant (from bounding box center against the 1120x960 midpoint) |
| Why crops | With the full image, the model described two regions for one vertical defect |
| Prompt | Maintenance-inspector role, asks for component name, "describe only what is directly visible", under 100 words |
| Sampling | temperature 0.1, do_sample True, max_new_tokens 150 |
| Output | One description per annotation, saved after every file |
| Runtime | About 7 hours on the laptop |

Known issues:
- Some descriptions contain stray non-English characters. They are filtered at training time.
- The prompt text is missing a space before "Use technical maintenance vocabulary". The data was generated with it, so it is documented instead of changed.
- Descriptions were written with the label supplied, so label words appear in the text.

## Milestone 3 - CLIP fine-tuning

Script: `src/finetune.py` -> `outputs/clip_finetuned/best_model.pt`, `final_model.pt`

| Setting | Value |
|---------|-------|
| Backbone | ViT-B/32, OpenAI weights, `quick_gelu=True` |
| Pairs | 624 (630 minus 6 dropped for over 2% non-ASCII text) |
| Split | Image-level stratified 60/20/20, seed 42: 232 train (367 regions), 78 val (135), 78 test (122) |
| Batch size | 8 (16 and ViT-L/14 ran out of memory) |
| Epochs | 10 (best saved at epoch 2) |
| Learning rate | 1e-5, 50 warmup steps |
| Loss temperature | 0.07 |
| Training time | About 5.5 minutes on MPS (367 train pairs) |
| Best val loss | 1.5934 at epoch 2 (after fixing split to image-level) |

Note: the earlier 80/20 region-level run (499/125, best val loss 1.0518) was superseded because multi-region images leaked across splits, and an initial GELU vs QuickGELU mismatch was fixed.

## Milestone 4 - Evaluation query set

Scripts: `src/generate_queries.py`, `src/curate_queries.py`, `src/populate_tier1.py`, `src/tag_queries.py` -> `outputs/eval_queries.json`

- Gemma (text only, temperature 0.5) wrote 3 candidate queries per description: 1,890 candidates.
- Deduplication (similarity 0.85) and a generic-term filter left 1,082.
- Manual selection gave 41 queries: Tier 1 (12, label words), Tier 2 (16, visual wording), Tier 3 (13, ambiguous).
- Fixed garbled Tier 1 queries (`q004`, `q010`, `q012`), mislabeled `q006`, typo in `q008`, and aligned `q019`/`q026` labels to `rust`.
- Tier 1 ground truth is label-based. Tier 2 and 3 ground truth was tagged manually via `src/tag_queries.py` (`q028` and `q032` had 0 matches in the test pool, leaving 39 scorable queries).

## Milestone 5 - FAISS indexes

Script: `src/embed.py --mode base|finetuned` -> `outputs/faiss/`

- One vector per annotated region (630 x 512), normalized, `IndexFlatIP` (cosine similarity).
- The original function-based `embed.py` segfaulted at model creation. It ran after GitHub Copilot rewrote it as a single-path script. The root cause was not isolated. CPU mode and `quick_gelu=True` did not fix it on their own.

## Milestone 6 - Evaluation and what it taught

Script: `src/query.py --mode base|finetuned --evaluate --top_k 10 --split test`

Current run scores 39 populated queries (12 Tier 1, 15 Tier 2, 12 Tier 3) on the 78-image test split with 95% bootstrap CIs:

| Run (test split, 39 queries) | P@10 | R@10 | MRR | Status |
|------------------------------|------|------|-----|--------|
| Base, full index (first run, T1) | 0.475 | 0.057 | 0.854 | Superseded |
| Fine-tuned, full index (first run, T1) | 0.867 | 0.105 | 0.917 | Superseded, inflated |
| Base, region-split valonly (T1) | 0.333 | 0.333 | 0.506 | Superseded |
| Fine-tuned, region-split valonly (T1) | 0.592 | 0.558 | 0.753 | Superseded |
| Base, image-split test (Tier 1 / Tier 2 / Tier 3 / Overall) | 0.350 / 0.167 / 0.108 / 0.205 | 0.210 / 0.476 / 0.361 / 0.359 | 0.576 / 0.433 / 0.181 / 0.400 | Current |
| Fine-tuned, image-split test (Tier 1 / Tier 2 / Tier 3 / Overall) | 0.800 / 0.153 / 0.117 / 0.341 | 0.509 / 0.428 / 0.375 / 0.437 | 0.903 / 0.249 / 0.265 / 0.455 | Current |

Findings:
- Tier 1 improved strongly (0.350 to 0.800 P@10), confirming the model learned the four defect labels.
- Tier 2 (visual wording without the label word) dropped slightly vs base CLIP (0.433 to 0.249 MRR), showing label-primed descriptions >77 tokens caused shortcutting and narrowed visual synonyms (`oxidation`, `corrosion`).
- Current result files are `base_test_results.json` and `finetuned_test_results.json`. Superseded files (`superseded_*` and `*_valonly_results.json`) remain for reference.

## Known limitations

- Enrichment prompts supplied the defect label, which biased fine-tuning toward label keywords over visual synonyms.
- CLIP reads at most 77 text tokens, so longer descriptions are cut.
- Test pool is 78 images across one component type (fuselage skin) and 4 classes.
- Tier 2 and 3 ground truth was pooled from top-20 results of both models rather than inspecting all 78 images per query.

## Next steps

| Step | Status |
|------|--------|
| Tag Tier 2 and Tier 3 ground truth on the held-out pool | Done (`src/tag_queries.py`) |
| Score all 41 queries, base versus fine-tuned | Done (39 populated, 2 empty) |
| Add a separate test split | Done (60/20/20 image-level) |
| Pluggable endpoint enrichment + pilot spec | Done (`src/enrich.py`, `docs/pilot_spec.md`) |
| Test concise unprimed descriptions / LoRA to preserve Tier 2 synonyms | Open |
| Use the 5,212 unlabeled images for pseudo-labels | Open |
| Pin exact package versions (`pip freeze`) | Done (direct dependencies pinned in `requirements.txt`) |
