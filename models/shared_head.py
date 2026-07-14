import torch.nn as nn


class SharedHead(nn.Module):

    def __init__(
        self,
        input_dim=1024,
        num_classes=10
    ):
        super().__init__()

        self.classifier = nn.Sequential(

            nn.Linear(
                input_dim,
                256
            ),

            nn.ReLU(),

            nn.Dropout(
                0.25
            ),

            nn.Linear(
                256,
                num_classes
            )
        )

    def forward(
        self,
        x
    ):
        return self.classifier(x)