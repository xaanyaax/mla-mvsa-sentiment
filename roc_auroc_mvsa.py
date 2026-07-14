import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.preprocessing import label_binarize

from datasets.mvsa_dataset import MVSADataset, LABEL_MAP
from models.mla_model import MLAModel
from utils.fusion import uncertainty_fusion

IDX_TO_LABEL = {idx: name for name, idx in LABEL_MAP.items()}
TARGET_NAMES = [IDX_TO_LABEL[i] for i in range(len(IDX_TO_LABEL))]
NUM_CLASSES = len(TARGET_NAMES)

DATA_ROOT = "/DATA/aanya/xaanyaax/mvsa_multiple/MVSA/data_original"
CAPTIONS_FILE = f"{DATA_ROOT}/captions_sentiment.txt"
IMAGE_DIR = f"{DATA_ROOT}/images"

CHECKPOINT = (
    "/DATA/aanya/xaanyaax/mvsa_multiple/mla_outputs/checkpoints/"
    "mla_mvsa_best.pt"
)

OUTPUT_FILE = "roc_auroc_mvsa.png"

# Must match train_mvsa.py exactly so this reconstructs the same
# held-out split — these rows were never trained on.
VAL_FRACTION = 0.1
SPLIT_SEED = 42
BATCH_SIZE = 32


def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    full_dataset = MVSADataset.from_csv(
        csv_file=CAPTIONS_FILE, image_dir=IMAGE_DIR, processor=processor
    )
    labels = [label for _, _, label in full_dataset.samples]

    _, val_samples = train_test_split(
        full_dataset.samples,
        test_size=VAL_FRACTION,
        random_state=SPLIT_SEED,
        stratify=labels,
    )

    val_dataset = MVSADataset(val_samples, IMAGE_DIR, processor)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Validation set size: {len(val_dataset)} (never seen in training)")

    model = MLAModel(num_classes=NUM_CLASSES, head_input_dim=512)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.to(device)
    model.eval()

    all_labels = []
    all_scores = []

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

            probs = F.softmax(fused_logits, dim=-1)

            all_labels.extend(batch["label"].cpu().tolist())
            all_scores.append(probs.cpu().numpy())

    y_true = np.array(all_labels)
    y_score = np.concatenate(all_scores, axis=0)
    y_true_bin = label_binarize(y_true, classes=list(range(NUM_CLASSES)))

    # -------------------------
    # Macro / micro AUROC (test/validation set only)
    # -------------------------
    macro_auroc = roc_auc_score(y_true_bin, y_score, average="macro")
    micro_auroc = roc_auc_score(y_true_bin, y_score, average="micro")

    print(f"\nMacro-average AUROC: {macro_auroc:.4f}")
    print(f"Micro-average AUROC: {micro_auroc:.4f}")

    # -------------------------
    # Plot: per-class ROC + micro-average ROC
    # -------------------------
    plt.figure(figsize=(7, 6))

    for i, name in enumerate(TARGET_NAMES):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_score[:, i])
        class_auroc = roc_auc_score(y_true_bin[:, i], y_score[:, i])
        plt.plot(fpr, tpr, label=f"{name} (AUROC = {class_auroc:.3f})")

    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), y_score.ravel())
    plt.plot(
        fpr_micro,
        tpr_micro,
        linestyle=":",
        linewidth=3,
        label=f"micro-average (AUROC = {micro_auroc:.3f})",
    )

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(
        f"MVSA: ROC Curves — Validation Set "
        f"(macro AUROC = {macro_auroc:.3f})"
    )
    plt.legend(loc="lower right")
    plt.grid(True)

    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

    print(f"Saved ROC curves to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
