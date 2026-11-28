import pandas as pd
import matplotlib.pyplot as plt

# Load training log
df = pd.read_csv("training_log.csv")

# Plot training and validation loss
plt.figure(figsize=(10, 6))

plt.plot(
    df["step"],
    df["train_loss"],
    label="Training Loss"
)

plt.plot(
    df["step"],
    df["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Training Steps")
plt.ylabel("Cross-Entropy Loss")
plt.title("GPT Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("training_loss.png")
plt.show()