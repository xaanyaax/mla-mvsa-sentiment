import pandas as pd
import matplotlib.pyplot as plt

METRICS_CSV = (
    "/DATA/aanya/xaanyaax/mvsa_multiple/mla_outputs/training_metrics_mvsa.csv"
)

OUTPUT_FILE = "accuracy_curve_mvsa.png"

df = pd.read_csv(METRICS_CSV)

plt.figure(figsize=(10, 6))

plt.plot(df["epoch"], df["train_acc"], label="Train Accuracy", marker="o")
plt.plot(
    df["epoch"], df["val_acc_fused"], label="Validation Accuracy", marker="o"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("MVSA: Training vs Validation Accuracy")

plt.legend()
plt.grid(True)

plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")

print(f"Saved accuracy curve to {OUTPUT_FILE}")
