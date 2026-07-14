import torch

from utils.gradient_memory import (
    GradientMemory
)

memory = GradientMemory(
    feature_dim=512
)

print(
    "Initial:",
    memory.P.shape
)

feature = torch.randn(
    512
)

P = memory.update(
    feature
)

print(
    "Updated:",
    P.shape
)

print(
    "Identity?",
    torch.equal(
        P,
        torch.eye(512)
    )
)