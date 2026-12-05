
import json
import pandas as pd
import matplotlib.pyplot as plt

from model import GPT, GPTConfig



models = {
    "S": "s_model",
    "M": "m_model",
    "L": "l_model"
}

parameter_counts = []
best_val_losses = []
model_names = []



for label, filename in models.items():

    # Load model configuration
    with open(
        f"logs/{filename}_config.json",
        "r"
    ) as f:
        config_data = json.load(f)

    model_config = GPTConfig(
        **config_data["model_config"]
    )

    # Initialize model
    model = GPT(model_config)

    # Count parameters
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    # Load training results
    df = pd.read_csv(
        f"logs/{filename}.csv"
    )

    # Find best validation loss
    best_loss = df["val_loss"].min()

    parameter_counts.append(total_params)
    best_val_losses.append(best_loss)
    model_names.append(label)

    print(f"{label} GPT:")
    print(f"Parameters: {total_params:,}")
    print(f"Best validation loss: {best_loss:.4f}")
    print("-" * 40)


plt.figure(figsize=(9, 6))

plt.plot(
    parameter_counts,
    best_val_losses,
    marker="o",
    linewidth=2
)

for i, name in enumerate(model_names):

    plt.annotate(
        f"{name} GPT",
        (
            parameter_counts[i],
            best_val_losses[i]
        ),
        xytext=(8, 8),
        textcoords="offset points"
    )

plt.xscale("log")

plt.xlabel("Number of Parameters (Log Scale)")
plt.ylabel("Best Validation Loss")

plt.title("Model Size vs. Best Validation Loss")

plt.grid(True, which="both", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "model_size_comparison.png",
    dpi=300
)

plt.show()
