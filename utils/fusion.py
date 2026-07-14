import torch
import torch.nn.functional as F


def entropy(logits):

    probs = F.softmax(
        logits,
        dim=-1
    )

    ent = -(
        probs *
        torch.log(
            probs + 1e-8
        )
    ).sum(dim=-1)

    return ent


def compute_weights(
    image_entropy,
    text_entropy
):

    max_entropy = torch.maximum(
        image_entropy,
        text_entropy
    )

    image_weight = torch.exp(
        max_entropy - image_entropy
    )

    text_weight = torch.exp(
        max_entropy - text_entropy
    )

    denom = (
        image_weight +
        text_weight
    )

    image_weight = (
        image_weight /
        denom
    )

    text_weight = (
        text_weight /
        denom
    )

    return (
        image_weight,
        text_weight
    )


def uncertainty_fusion(
    image_logits,
    text_logits
):

    image_entropy = entropy(
        image_logits
    )

    text_entropy = entropy(
        text_logits
    )

    (
        image_weight,
        text_weight
    ) = compute_weights(
        image_entropy,
        text_entropy
    )

    fused_logits = (
        image_weight.unsqueeze(1)
        * image_logits
        +
        text_weight.unsqueeze(1)
        * text_logits
    )

    return {
        "fused_logits": fused_logits,
        "image_weight": image_weight,
        "text_weight": text_weight,
        "image_entropy": image_entropy,
        "text_entropy": text_entropy
    }