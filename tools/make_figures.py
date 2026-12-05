import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN_ORDER = ["S", "M", "L", "A1", "A2", "A3", "A4", "A5"]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    runs = {r["run_id"]: r for r in read_csv("runs.csv")}
    os.makedirs("figures", exist_ok=True)

    # Figure 1: holdout-shard loss curves of all runs
    plt.figure(figsize=(8, 5))
    for run_id in RUN_ORDER:
        path = f"logs/{run_id}.csv"
        if not os.path.exists(path):
            continue
        rows = read_csv(path)
        steps = [int(r["step"]) for r in rows]
        vals = [float(r["val_loss"]) for r in rows]
        plt.plot(steps, vals, label=run_id)
    if "bigram" in runs:
        plt.axhline(float(runs["bigram"]["best_val_loss"]), color="gray", linestyle="--", label="bigram")
    plt.xlabel("training step")
    plt.ylabel("holdout-shard loss (nats/token)")
    plt.title("Holdout-shard loss of all runs")
    plt.ylim(top=7.2)
    plt.grid(alpha=0.3)
    plt.legend(ncol=3)
    plt.tight_layout()
    plt.savefig("figures/fig1_holdout_curves.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    xs, ys = [], []
    for run_id in ["S", "M", "L"]:
        if run_id in runs:
            xs.append(int(runs[run_id]["params"]))
            ys.append(float(runs[run_id]["best_val_loss"]))
            plt.annotate(run_id, (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 6))
    plt.plot(xs, ys, marker="o")
    plt.xscale("log")
    plt.xlabel("parameters (log scale)")
    plt.ylabel("best holdout-shard loss (nats/token)")
    plt.title("Scaling: S, M, L")
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig("figures/fig2_scaling.png", dpi=200)
    plt.close()

    print("run_id  params     best_holdout  final_train  tokens/s  wall_min  ablation")
    for run_id in ["bigram"] + RUN_ORDER:
        r = runs.get(run_id)
        if r:
            print(f"{run_id:7s} {int(float(r['params'])):>9,d}  {float(r['best_val_loss']):>11.4f}  "
                  f"{float(r['final_train_loss']):>10.4f}  {float(r['tokens_per_sec']):>8.0f}  "
                  f"{float(r['wall_time_min']):>8.2f}  {r['ablation']}")
    print("figures written to figures/")


if __name__ == "__main__":
    main()