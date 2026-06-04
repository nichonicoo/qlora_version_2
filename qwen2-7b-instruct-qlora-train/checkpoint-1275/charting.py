import json
import pandas as pd
import matplotlib.pyplot as plt

# =========================
# LOAD JSON
# =========================
with open("trainer_state.json", "r") as f:
    data = json.load(f)

df = pd.DataFrame(data["log_history"])

print(df.columns)  # cek isi kolom

# =========================
# FILTER DATA
# =========================
train_loss = df[df["loss"].notna()]

# eval loss (kalau ada)
if "eval_loss" in df.columns:
    eval_loss = df[df["eval_loss"].notna()]
else:
    eval_loss = None

# optional: accuracy
if "mean_token_accuracy" in df.columns:
    acc = df[df["mean_token_accuracy"].notna()]
else:
    acc = None

# =========================
# PLOT LOSS
# =========================
plt.figure()
plt.plot(train_loss["step"], train_loss["loss"], label="Train Loss")

if eval_loss is not None:
    plt.plot(eval_loss["step"], eval_loss["eval_loss"], label="Validation Loss")

plt.xlabel("Step")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.grid()

plt.savefig("loss_curve.png")   # save image
plt.show()

# =========================
# PLOT ACCURACY (BONUS)
# =========================
if acc is not None:
    plt.figure()
    plt.plot(acc["step"], acc["mean_token_accuracy"])
    plt.xlabel("Step")
    plt.ylabel("Token Accuracy")
    plt.title("Training Accuracy")
    plt.grid()

    plt.savefig("accuracy_curve.png")
    plt.show()