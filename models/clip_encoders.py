import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import CLIPModel


class CLIPEncoders(nn.Module):

    def __init__(
        self,
        model_name="openai/clip-vit-base-patch32"
    ):
        super().__init__()

        self.clip = CLIPModel.from_pretrained(
            model_name
        )

    def image_forward(
        self,
        pixel_values
    ):

        image_features = self.clip.get_image_features(
            pixel_values=pixel_values
        )

        # Some transformers versions / call paths can return a
        # BaseModelOutputWithPooling instead of a raw tensor.
        if not torch.is_tensor(image_features):
            if hasattr(image_features, "pooler_output"):
                image_features = image_features.pooler_output
            else:
                image_features = image_features.last_hidden_state[:, 0, :]

        image_features = F.normalize(
            image_features,
            p=2,
            dim=-1
        )

        return image_features

    def text_forward(
        self,
        input_ids,
        attention_mask
    ):

        text_features = (
            self.clip.get_text_features(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        )

        if not torch.is_tensor(text_features):
            if hasattr(text_features, "pooler_output"):
                text_features = text_features.pooler_output
            else:
                text_features = text_features.last_hidden_state[:, 0, :]

        text_features = F.normalize(
            text_features,
            p=2,
            dim=-1
        )

        return text_features