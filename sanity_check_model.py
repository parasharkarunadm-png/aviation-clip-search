from src.model import processor, model

# Sanity check inference
# image = Image.open("data/raw/aircraft_fuselage_coco/images/370.jpg")

# messages = [
#     {
#         "role": "user",
#         "content": [
#             {"type": "image", "image": image},
#             {"type": "text", "text": "Describe what you see in this image in detail."}
#         ]
#     }
# ]

# inputs = processor.apply_chat_template(
#     messages,
#     add_generation_prompt=True,
#     tokenize=True,
#     return_tensors="pt",
#     return_dict=True
# ).to("mps")

# with torch.no_grad():
#     output = model.generate(
#         **inputs,
#         max_new_tokens=200,
#         do_sample=False
#     )

# # Decode only the generated tokens, not the input prompt
# input_len = inputs["input_ids"].shape[-1]
# print(processor.decode(output[0][input_len:], skip_special_tokens=True))