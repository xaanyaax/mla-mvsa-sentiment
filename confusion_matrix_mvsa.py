import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader
from transformers import CLIPProcessor
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

from datasets.mvsa_dataset import MVSADataset, LABEL_MAP
from models.mla_model import MLAModel
from utils.fusion import uncertainty_fusion

IDX_TO_LABEL = {idx: name for name, idx in LABEL_MAP.items()}
TARGET_NAMES = [IDX_TO_LABEL[i] for i in range(len(IDX_TO_LABEL))]

DATA_ROOT = "/DATA/aanya/xaanyaax/mvsa_multiple/MVSA/data_original"
CAPTIONS_FILE = f"{DATA_ROOT}/captions_sentiment.txt"
IMAGE_DIR = f"{DATA_ROOT}/images"

CHECKPOINT = (
    "/DATA/aanya/xaanyaax/mvsa_multiple/mla_outputs/checkpoints/"
    "mla_mvsa_best.pt"
)

OUTPUT_FILE = "confusion_matrix_mvsa.png"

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

    model = MLAModel(num_classes=len(TARGET_NAMES), head_input_dim=512)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.to(device)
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

    cm = confusion_matrix(all_labels, all_preds)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    annot = np.array(
        [
            [f"{cm[i, j]}\n({cm_pct[i, j]:.1f}%)" for j in range(cm.shape[1])]
            for i in range(cm.shape[0])
        ]
    )

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("MVSA: Validation Set Confusion Matrix (fused prediction)")

    plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

    print(f"\nConfusion matrix (rows=true, cols=pred) {TARGET_NAMES}:")
    print(cm)
    print(f"\nSaved confusion matrix to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
