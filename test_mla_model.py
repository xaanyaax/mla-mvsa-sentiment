import torch
from PIL import Image
import requests

from transformers import CLIPProcessor

from models.mla_model import MLAModel


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    model = MLAModel(
        num_classes=10
    ).to(device)

    model.eval()

    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    image_url = (
        "http://images.cocodataset.org/"
        "val2017/000000039769.jpg"
    )

    image = Image.open(
        requests.get(
            image_url,
            stream=True
        ).raw
    ).convert("RGB")

    caption = "a cat sitting on a sofa"

    inputs = processor(
        text=[caption],
        images=image,
        return_tensors="pt",
        padding=True
    )

    pixel_values = inputs[
        "pixel_values"
    ].to(device)

    input_ids = inputs[
        "input_ids"
    ].to(device)

    attention_mask = inputs[
        "attention_mask"
    ].to(device)

    with torch.no_grad():

        image_features, image_logits = (
            model.forward_image(
                pixel_values
            )
        )

        text_features, text_logits = (
            model.forward_text(
                input_ids,
                attention_mask
            )
        )

    print("\nIMAGE BRANCH")
    print(
        "Feature Shape:",
        image_features.shape
    )
    print(
        "Logits Shape:",
        image_logits.shape
    )

    print("\nTEXT BRANCH")
    print(
        "Feature Shape:",
        text_features.shape
    )
    print(
        "Logits Shape:",
        text_logits.shape
    )


if __name__ == "__main__":
    main()