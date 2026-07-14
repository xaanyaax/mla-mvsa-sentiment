import torch
import torch.nn as nn

from models.clip_encoders import CLIPEncoders
from models.shared_head import SharedHead


class MLAModel(nn.Module):

    def __init__(
        self,
        num_classes,
        head_input_dim=1024
    ):
        super().__init__()

        self.encoders = CLIPEncoders()

        self.shared_head = SharedHead(
            input_dim=head_input_dim,
            num_classes=num_classes
        )

    def forward_image(
        self,
        pixel_values
    ):

        image_features = (
            self.encoders.image_forward(
                pixel_values
            )
        )

        logits = self.shared_head(
            image_features
        )

        return image_features, logits

    def forward_text(
        self,
        input_ids,
        attention_mask
    ):

        text_features = (
            self.encoders.text_forward(
                input_ids,
                attention_mask
            )
        )

        logits = self.shared_head(
            text_features
        )

        return text_features, logits

    def forward_pair(
        self,
        pixel_values,
        input_ids,
        attention_mask
    ):

        image_features = (
            self.encoders.image_forward(
                pixel_values
            )
        )

        text_features = (
            self.encoders.text_forward(
                input_ids,
                attention_mask
            )
        )

        fused = torch.cat(
            [image_features, text_features],
            dim=-1
        )

        logits = self.shared_head(fused)

        return image_features, text_features, logits