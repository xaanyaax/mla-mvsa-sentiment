import csv
import os
from collections import Counter

import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from datasets.mvsa_dataset import MVSADataset, LABEL_MAP
from models.mla_model import MLAModel
from trainer.mla_trainer import MLATrainer
from utils.gradient_memory import GradientMemory
from utils.fusion import uncertainty_fusion

IDX_TO_LABEL = {idx: name for name, idx in LABEL_MAP.items()}
TARGET_NAMES = [IDX_TO_LABEL[i] for i in range(len(IDX_TO_LABEL))]


def main():

    # -------------------------
    # Device
    # -------------------------
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # -------------------------
    # Dataset Paths
    # -------------------------
    DATA_ROOT = "/DATA/aanya/xaanyaax/mvsa_multiple/MVSA/data_original"
    CAPTIONS_FILE = os.path.join(DATA_ROOT, "captions_sentiment.txt")
    IMAGE_DIR = os.path.join(DATA_ROOT, "images")

    # /home is essentially out of space on this machine, so checkpoints
    # and anything large must live on /DATA instead.
    OUTPUT_DIR = "/DATA/aanya/xaanyaax/mvsa_multiple/mla_outputs"
    CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
    METRICS_CSV = os.path.join(OUTPUT_DIR, "training_metrics_mvsa.csv")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    # -------------------------
    # Hyperparameters
    # -------------------------
    BATCH_SIZE = 32
    NUM_EPOCHS = 15
    EARLY_STOP_PATIENCE = 3
    NUM_WORKERS = 4

    IMAGE_LR = 1e-5
    TEXT_LR = 1e-5
    HEAD_LR = 1e-4
    LABEL_SMOOTHING = 0.05

    NUM_CLASSES = 3
    VAL_FRACTION = 0.1
    SPLIT_SEED = 42

    # -------------------------
    # CLIP Processor
    # -------------------------
    processor = CLIPProcessor.from_pretrained(
        "openai/clip-vit-base-patch32"
    )

    # -------------------------
    # Dataset: stratified train/val split
    # -------------------------
    full_dataset = MVSADataset.from_csv(
        csv_file=CAPTIONS_FILE,
        image_dir=IMAGE_DIR,
        processor=processor,
    )

    labels = [label for _, _, label in full_dataset.samples]

    train_samples, val_samples = train_test_split(
        full_dataset.samples,
        test_size=VAL_FRACTION,
        random_state=SPLIT_SEED,
        stratify=labels,
    )

    train_dataset = MVSADataset(train_samples, IMAGE_DIR, processor)
    val_dataset = MVSADataset(val_samples, IMAGE_DIR, processor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    print(
        f"Train Size: {len(train_dataset)} | "
        f"Val Size: {len(val_dataset)}"
    )

    # -------------------------
    # Class weights (balanced), from the train split only
    # -------------------------
    train_counts = Counter(label for _, _, label in train_samples)
    total_train = sum(train_counts.values())

    class_weights = torch.tensor(
        [
            total_train / (NUM_CLASSES * train_counts[c])
            for c in range(NUM_CLASSES)
        ],
        dtype=torch.float,
    ).to(device)

    print(f"Train class counts: {dict(train_counts)}")
    print(f"Class weights: {class_weights.tolist()}")

    # -------------------------
    # Model
    # -------------------------
    model = MLAModel(num_classes=NUM_CLASSES, head_input_dim=512).to(device)

    # -------------------------
    # Gradient Memory
    # -------------------------
    memory = GradientMemory(feature_dim=512)

    # -------------------------
    # Optimizers
    # -------------------------
    image_optimizer = torch.optim.AdamW(
        model.encoders.clip.vision_model.parameters(),
        lr=IMAGE_LR
    )

    text_optimizer = torch.optim.AdamW(
        model.encoders.clip.text_model.parameters(),
        lr=TEXT_LR
    )

    head_optimizer = torch.optim.AdamW(
        model.shared_head.parameters(),
        lr=HEAD_LR
    )

    # -------------------------
    # Trainer
    # -------------------------
    trainer = MLATrainer(
        model=model,
        image_optimizer=image_optimizer,
        text_optimizer=text_optimizer,
        head_optimizer=head_optimizer,
        gradient_memory=memory,
        class_weights=class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    # -------------------------
    # Training Loop (alternating unimodal adaptation)
    # -------------------------
    best_val_acc = -1.0
    epochs_no_improve = 0
    metrics_rows = []

    for epoch in range(NUM_EPOCHS):

        print(f"\n{'=' * 50}")
        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print(f"{'=' * 50}\n")

        model.train()

        train_losses = []
        train_accs = []

        for step, batch in enumerate(train_loader):

            batch = {k: v.to(device) for k, v in batch.items()}

            if step % 2 == 0:
                metrics = trainer.train_image_step(batch)
                tag = "IMAGE"
            else:
                metrics = trainer.train_text_step(batch)
                tag = "TEXT "

            train_losses.append(metrics["loss"])
            train_accs.append(metrics["accuracy"])

            if step % 50 == 0:
                print(
                    f"[{tag}] Epoch {epoch + 1} "
                    f"Step {step} "
                    f"Loss: {metrics['loss']:.4f} "
                    f"Acc: {metrics['accuracy']:.4f}"
                )

        # -------------------------
        # Validation: fuse the two unimodal branches by
        # prediction-confidence (entropy), exactly as infer.py does.
        # -------------------------
        model.eval()

        val_losses = []
        fused_correct = 0
        image_correct = 0
        text_correct = 0
        total = 0

        with torch.no_grad():

            for batch in val_loader:

                batch = {k: v.to(device) for k, v in batch.items()}
                labels_batch = batch["label"]

                _, image_logits = model.forward_image(batch["pixel_values"])
                _, text_logits = model.forward_text(
                    batch["input_ids"], batch["attention_mask"]
                )

                fusion_out = uncertainty_fusion(image_logits, text_logits)
                fused_logits = fusion_out["fused_logits"]

                loss = F.cross_entropy(
                    fused_logits, labels_batch, weight=class_weights
                )
                val_losses.append(loss.item())

                fused_correct += (
                    fused_logits.argmax(dim=-1) == labels_batch
                ).sum().item()
                image_correct += (
                    image_logits.argmax(dim=-1) == labels_batch
                ).sum().item()
                text_correct += (
                    text_logits.argmax(dim=-1) == labels_batch
                ).sum().item()
                total += labels_batch.size(0)

        avg_train_loss = sum(train_losses) / len(train_losses)
        avg_train_acc = sum(train_accs) / len(train_accs)
        avg_val_loss = sum(val_losses) / len(val_losses)
        fused_val_acc = fused_correct / total
        image_val_acc = image_correct / total
        text_val_acc = text_correct / total

        print(f"\nEpoch {epoch + 1} Summary:")
        print(
            f"  Train Loss: {avg_train_loss:.4f} | "
            f"Train Acc:  {avg_train_acc:.4f}"
        )
        print(
            f"  Val   Loss: {avg_val_loss:.4f} | "
            f"Val   Acc (fused): {fused_val_acc:.4f} "
            f"(image-only: {image_val_acc:.4f}, "
            f"text-only: {text_val_acc:.4f})"
        )

        metrics_rows.append(
            [
                epoch + 1,
                avg_train_loss,
                avg_train_acc,
                avg_val_loss,
                fused_val_acc,
                image_val_acc,
                text_val_acc,
            ]
        )

        last_checkpoint_path = os.path.join(
            CHECKPOINT_DIR, f"mla_mvsa_epoch_{epoch + 1}.pt"
        )
        torch.save(model.state_dict(), last_checkpoint_path)

        if fused_val_acc > best_val_acc:
            best_val_acc = fused_val_acc
            epochs_no_improve = 0
            best_checkpoint_path = os.path.join(
                CHECKPOINT_DIR, "mla_mvsa_best.pt"
            )
            torch.save(model.state_dict(), best_checkpoint_path)
            print(f"Best model saved (fused val acc: {best_val_acc:.4f})")
        else:
            epochs_no_improve += 1
            print(
                f"No improvement for {epochs_no_improve} epoch(s) "
                f"(best: {best_val_acc:.4f})"
            )

            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                print(
                    f"\nEarly stopping: no val improvement for "
                    f"{EARLY_STOP_PATIENCE} consecutive epochs."
                )
                break

    # -------------------------
    # Write per-epoch metrics CSV
    # -------------------------
    with open(METRICS_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc_fused",
                "val_acc_image",
                "val_acc_text",
            ]
        )
        writer.writerows(metrics_rows)

    print(f"\nSaved per-epoch metrics to {METRICS_CSV}")

    # -------------------------
    # Final evaluation with the best checkpoint
    # -------------------------
    best_checkpoint_path = os.path.join(CHECKPOINT_DIR, "mla_mvsa_best.pt")
    model.load_state_dict(
        torch.load(best_checkpoint_path, map_location=device)
    )
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}

            _, image_logits = model.forward_image(batch["pixel_values"])
            _, text_logits = model.forward_text(
                batch["input_ids"], batch["attention_mask"]
            )
            fused_logits = uncertainty_fusion(
                image_logits, text_logits
            )["fused_logits"]

            preds = fused_logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["label"].cpu().tolist())

    print(f"\n{'=' * 50}")
    print(f"Final Validation Report (best checkpoint, fused prediction)")
    print(f"{'=' * 50}\n")
    print(
        classification_report(
            all_labels, all_preds, target_names=TARGET_NAMES, zero_division=0
        )
    )
    print("Confusion matrix (rows=true, cols=pred):")
    print(TARGET_NAMES)
    print(confusion_matrix(all_labels, all_preds))

    print("\nTraining Complete.")


if __name__ == "__main__":
    main()
