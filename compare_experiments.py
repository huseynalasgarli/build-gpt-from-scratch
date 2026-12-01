import pandas as pd

# Each experiment and its corresponding training log
experiments = {
    "A1 - No Position Embeddings": "logs/a1_no_position.csv",
    "A2 - Post-LayerNorm": "logs/a2_post_ln.csv",
    "A3 - High Learning Rate": "logs/a3_high_lr.csv",
    "A4 - High Dropout": "logs/a4_high_dropout.csv",
    "A4 - No Dropout (High LR)": "logs/a4_no_dropout.csv",
    "A5 - No Dropout": "logs/a5_no_dropout.csv",
    "Small GPT": "logs/s_model.csv",
    "Medium GPT": "logs/m_model.csv",
    "Large GPT": "logs/l_model.csv"
}

results = []

# Read the final training results from every CSV
for name, file_path in experiments.items():

    df = pd.read_csv(file_path)

    final_row = df.iloc[-1]

    train_loss = final_row["train_loss"]
    val_loss = final_row["val_loss"]

    generalization_gap = val_loss - train_loss

    results.append({
        "Experiment": name,
        "Step": final_row["step"],
        "Train Loss": train_loss,
        "Validation Loss": val_loss,
        "Generalization Gap": generalization_gap
    })

# Convert results into a DataFrame
results_df = pd.DataFrame(results)

# Sort experiments by validation loss
results_df = results_df.sort_values(
    by="Validation Loss"
)

# Display the comparison
print("\n===== GPT EXPERIMENT COMPARISON =====\n")

print(results_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\n===== BEST VALIDATION RESULT =====\n")

best_model = results_df.iloc[0]

print(f"Best experiment: {best_model['Experiment']}")
print(f"Validation loss: {best_model['Validation Loss']:.4f}")
print(f"Training loss: {best_model['Train Loss']:.4f}")
