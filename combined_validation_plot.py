
import pandas as pd
import matplotlib.pyplot as plt

# Load combined experiment results
df = pd.read_csv("runs.csv")

plt.figure(figsize=(12, 7))

# Plot validation loss for each experiment
for experiment in df["experiment"].unique():

    experiment_data = df[
        df["experiment"] == experiment
    ]

    plt.plot(
        experiment_data["step"],
        experiment_data["val_loss"],
        marker="o",
        label=experiment
    )

plt.xlabel("Training Steps")
plt.ylabel("Validation Loss")

plt.title("Validation Loss Comparison Across All Experiments")

plt.legend(
    title="Experiments",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "combined_validation_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Combined validation-loss graph saved!")
