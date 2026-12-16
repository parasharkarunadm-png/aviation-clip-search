from transformers import AutoProcessor, AutoModelForImageTextToText
from PIL import Image
import torch

model_id = "google/gemma-4-e2b-it"

processor = AutoProcessor.from_pretrained(model_id, use_fast=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="mps"
)

print("Model loaded successfully")
# print(f"Memory allocated: {torch.mps.current_allocated_memory() / 1e9:.2f} GB")