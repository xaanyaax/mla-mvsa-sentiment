import requests
import torch

from PIL import Image

from transformers import CLIPProcessor

from models.clip_encoders import CLIPEncoders


processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

model = CLIPEncoders()

url = "http://images.cocodataset.org/val2017/000000039769.jpg"

image = Image.open(
    requests.get(
        url,
        stream=True
    ).raw
)

caption = "a cat sitting on a sofa"

inputs = processor(
    text=[caption],
    images=image,
    return_tensors="pt",
    padding=True
)

with torch.no_grad():

    image_features = model.image_forward(
        inputs["pixel_values"]
    )

    text_features = model.text_forward(
        inputs["input_ids"],
        inputs["attention_mask"]
    )

print(image_features.shape)
print(text_features.shape)