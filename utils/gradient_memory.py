import torch

class GradientMemory:

    def __init__(
        self,
        feature_dim=768,
        alpha=0.1
    ):

        self.alpha = alpha

        self.feature_dim = feature_dim

        self.P = torch.eye(
            feature_dim
        )

    @torch.no_grad()
    def update(
        self,
        avg_feature
    ):

        device = avg_feature.device

        if self.P.device != device:

            self.P = self.P.to(device)

        avg_feature = (
            avg_feature.unsqueeze(1)
        )

        numerator = (
            self.P @ avg_feature
        )

        denominator = (
            self.alpha
            +
            avg_feature.T
            @ self.P
            @ avg_feature
        )

        q = (
            numerator /
            denominator
        )

        self.P = (
            self.P
            -
            q
            @
            (
                avg_feature.T
                @ self.P
            )
        )

        return self.P