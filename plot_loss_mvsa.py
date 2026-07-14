import pandas as pd
import matplotlib.pyplot as plt

METRICS_CSV = (
    "/DATA/aanya/xaanyaax/mvsa_multiple/mla_outputs/training_metrics_mvsa.csv"
)

OUTPUT_FILE = "loss_curve_mvsa.png"

df = pd.read_csv(METRICS_CSV)

plt.figure(figsize=(10, 6))

plt.plot(df["epoch"], df["train_loss"], label="Train Loss", marker="o")
plt.plot(df["epoch"], df["val_loss"], label="Validation Loss", marker="o")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MVSA: Training vs Validation Loss")

plt.legend()
plt.grid(True)

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

print(f"Saved loss curve to {OUTPUT_FILE}")
