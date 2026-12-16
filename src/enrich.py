# src/enrich.py

import argparse
import base64
import io
import json
import os
import urllib.request
import torch
from PIL import Image
from tqdm import tqdm

# Paths
ANNOTATIONS_DIR = "data/raw/aircraft_fuselage_coco/annotations"
IMAGES_DIR = "data/raw/aircraft_fuselage_coco/images"
OUTPUT_PATH = "outputs/enriched_descriptions.json"

IMAGE_WIDTH = 1120
IMAGE_HEIGHT = 960

def derive_quadrant(x, y, width, height):
    center_x = x + (width / 2)
    center_y = y + (height / 2)
    vertical = "upper" if center_y < IMAGE_HEIGHT / 2 else "lower"
    horizontal = "left" if center_x < IMAGE_WIDTH / 2 else "right"
    return f"{vertical} {horizontal}"

def build_prompt(label, quadrant):
    return (
        f"You are an aircraft maintenance visual inspector. "
        f"Describe the defect visible in this image for use in a technical search system. "
        f"Defect type: {label}. Location: {quadrant} of the image. "
        f"Describe the visual appearance, surface characteristics, color, texture, extent, "
        f"and surrounding context. If identifiable, name the aircraft component "
        f"(e.g. fuselage skin, rivet line, panel joint). "
        f"Describe only what is directly visible. Do not infer causes or speculate about areas outside the defect region."
        f"Use technical maintenance vocabulary. Keep the description under 100 words."
    )

def generate_description_local(image, prompt, processor, model):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt}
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
            max_new_tokens=150,
            do_sample=True,
            temperature=0.1
        )

    input_len = inputs["input_ids"].shape[-1]
    return processor.decode(output[0][input_len:], skip_special_tokens=True)


def encode_image_data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def generate_description_endpoint(image, prompt, endpoint_url, model_name, api_key=None, timeout=60):
    payload = {
        "model": model_name,
        "temperature": 0.1,
        "max_tokens": 150,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(image)}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    content = data["choices"][0]["message"]["content"]
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def build_generator(backend):
    if backend == "local":
        from model import processor, model
        return lambda image, prompt: generate_description_local(image, prompt, processor, model)

    endpoint_url = os.environ.get("ENRICH_ENDPOINT_URL", "").strip()
    model_name = os.environ.get("ENRICH_MODEL", "").strip()
    api_key = os.environ.get("ENRICH_API_KEY", "").strip() or None
    if not endpoint_url or not model_name:
        raise RuntimeError(
            "Endpoint backend requires ENRICH_ENDPOINT_URL and ENRICH_MODEL environment variables."
        )
    return lambda image, prompt: generate_description_endpoint(
        image, prompt, endpoint_url, model_name, api_key=api_key
    )


def run_enrichment(backend="local", output_path=OUTPUT_PATH):
    generate_fn = build_generator(backend)
    results = []
    json_files = sorted([f for f in os.listdir(ANNOTATIONS_DIR) if f.endswith(".json")])

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for fname in tqdm(json_files):
        ann_path = os.path.join(ANNOTATIONS_DIR, fname)

        try:
            with open(ann_path) as f:
                data = json.load(f)

            for item in data:
                image_file = item["image"]
                image_path = os.path.join(IMAGES_DIR, image_file)

                if not os.path.exists(image_path):
                    print(f"Image not found: {image_file}, skipping")
                    continue

                image = Image.open(image_path).convert("RGB")

                for ann in item.get("annotations", []):
                    label = ann["label"]
                    coords = ann["coordinates"]
                    region = image.crop((
                        int(coords["x"]),
                        int(coords["y"]),
                        int(coords["x"] + coords["width"]),
                        int(coords["y"] + coords["height"])
                    ))
                    quadrant = derive_quadrant(
                        coords["x"], coords["y"],
                        coords["width"], coords["height"]
                    )
                    prompt = build_prompt(label, quadrant)
                    description = generate_fn(region, prompt)

                    record = {
                        "image": image_file,
                        "label": label,
                        "quadrant": quadrant,
                        "description": description
                    }
                    results.append(record)

            # Checkpoint save after each file
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2)

        except Exception as e:
            print(f"Error processing {fname}: {e}, skipping")
            continue

    print(f"\nDone. {len(results)} descriptions saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["local", "endpoint"], default="local")
    parser.add_argument("--output", type=str, default=OUTPUT_PATH)
    args = parser.parse_args()
    run_enrichment(backend=args.backend, output_path=args.output)