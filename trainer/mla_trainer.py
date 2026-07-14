import torch
import torch.nn.functional as F


class MLATrainer:

    def __init__(
        self,
        model,
        image_optimizer,
        text_optimizer,
        head_optimizer,
        gradient_memory,
        class_weights=None,
        label_smoothing=0.0
    ):

        self.model = model

        self.image_optimizer = image_optimizer

        self.text_optimizer = text_optimizer

        self.head_optimizer = head_optimizer

        self.gradient_memory = gradient_memory

        self.class_weights = class_weights

        self.label_smoothing = label_smoothing

    def train_image_step(
        self,
        batch
    ):

        features, logits = (
            self.model.forward_image(
                batch["pixel_values"]
            )
        )

        loss = F.cross_entropy(
            logits,
            batch["label"],
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )

        self.image_optimizer.zero_grad()
        self.head_optimizer.zero_grad()

        loss.backward()

        avg_feature = (
            features.mean(dim=0)
        )

        P = self.gradient_memory.update(
            avg_feature.detach()
        )

        for p in self.model.shared_head.parameters():

            if p.grad is None:
                continue

            if (
                p.grad.ndim == 2
                and
                p.grad.shape[1] == P.shape[0]
            ):
                p.grad = p.grad @ P

        self.image_optimizer.step()
        self.head_optimizer.step()

        preds = logits.argmax(dim=-1)
        accuracy = (
            preds == batch["label"]
        ).float().mean().item()

        return {
            "loss": loss.item(),
            "accuracy": accuracy
        }

    def train_text_step(
        self,
        batch
    ):

        features, logits = (
            self.model.forward_text(
                batch["input_ids"],
                batch["attention_mask"]
            )
        )

        loss = F.cross_entropy(
            logits,
            batch["label"],
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )

        self.text_optimizer.zero_grad()
        self.head_optimizer.zero_grad()

        loss.backward()

        avg_feature = (
            features.mean(dim=0)
        )

        P = self.gradient_memory.update(
            avg_feature.detach()
        )

        for p in self.model.shared_head.parameters():

            if p.grad is None:
                continue

            if (
                p.grad.ndim == 2
                and
                p.grad.shape[1] == P.shape[0]
            ):
                p.grad = p.grad @ P

        self.text_optimizer.step()
        self.head_optimizer.step()

        preds = logits.argmax(dim=-1)
        accuracy = (
            preds == batch["label"]
        ).float().mean().item()

        return {
            "loss": loss.item(),
            "accuracy": accuracy
        }

    def train_pair_step(
        self,
        batch
    ):

        _, _, logits = (
            self.model.forward_pair(
                batch["pixel_values"],
                batch["input_ids"],
                batch["attention_mask"]
            )
        )

        loss = F.cross_entropy(
            logits,
            batch["label"],
            weight=self.class_weights,
            label_smoothing=self.label_smoothing
        )

        self.head_optimizer.zero_grad()

        loss.backward()

        self.head_optimizer.step()

        preds = logits.argmax(dim=-1)
        accuracy = (
            preds == batch["label"]
        ).float().mean().item()

        return {
            "loss": loss.item(),
            "accuracy": accuracy
        }