import argparse
import ast
import csv
import os
import re
import subprocess
import sys

HEADER = "# hw1-build: caspian-7"
CODE_FILES = ["tokenizer.py", "model.py", "train.py", "bigram.py", "generate.py"]
FORBIDDEN = [r"nn\.MultiheadAttention", r"nn\.Transformer", r"scaled_dot_product_attention",
             r"\btransformers\b", r"\btiktoken\b", r"\btokenizers\b", r"\bsentencepiece\b", r"\bminbpe\b"]
LOG_COLS = ["step", "train_loss", "val_loss", "lr", "tokens_seen"]
RUNS_COLS = ["run_id", "n_layer", "n_head", "n_embd", "block_size", "max_lr", "max_steps", "ablation",
             "params", "best_val_loss", "final_train_loss", "tokens_per_sec", "wall_time_min"]
REQUIRED_RUNS = ["S", "M", "L", "A1", "A2", "A3", "A4", "A5", "bigram"]

problems, warnings = [], []


def fail(msg):
    problems.append(msg)


def warn(msg):
    warnings.append(msg)


def check_code(root):
    for name in CODE_FILES:
        path = os.path.join(root, name)
        if not os.path.exists(path):
            fail(f"missing {name}")
            continue
        src = open(path, encoding="utf-8").read()
        if src.split("\n", 1)[0].strip() != HEADER:
            fail(f"{name}: first line must be '{HEADER}'")
        for pat in FORBIDDEN:
            if re.search(pat, src):
                fail(f"{name}: forbidden pattern {pat!r} found (also in comments/docstrings!)")
        tree = ast.parse(src)
        for node in tree.body:
            ok = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef,
                                   ast.Assign, ast.AnnAssign))
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                ok = True                                    # module docstring
            if isinstance(node, ast.If) and "__main__" in ast.unparse(node.test):
                ok = True
            if not ok:
                fail(f"{name}: top-level statement at line {node.lineno} runs on import")
            if isinstance(node, ast.Assign) and any(isinstance(n, ast.Call) for n in ast.walk(node.value)):
                warn(f"{name}: line {node.lineno} calls a function at import time - is it side-effect free?")
    for extra in os.listdir(root):
        if extra.endswith(".py"):
            first = open(os.path.join(root, extra), encoding="utf-8").readline().strip()
            if first != HEADER:
                fail(f"{extra}: first line must be '{HEADER}'")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f)), csv.DictReader(open(path, newline="", encoding="utf-8")).fieldnames


def check_results(root):
    for need in ["tokenizer.json", "runs.csv", "samples.txt", "git_log.txt", "report.pdf", "ai_disclosure.md"]:
        if not os.path.exists(os.path.join(root, need)):
            fail(f"missing {need}")
    if not os.path.isdir(os.path.join(root, "configs")) or not os.path.isdir(os.path.join(root, "logs")):
        fail("configs/ or logs/ missing")
        return

    runs_path = os.path.join(root, "runs.csv")
    if os.path.exists(runs_path):
        rows, cols = read_csv(runs_path)
        if cols != RUNS_COLS:
            fail(f"runs.csv columns differ from the specification: {cols}")
        ids = [r["run_id"] for r in rows]
        for rid in REQUIRED_RUNS:
            if rid not in ids:
                fail(f"runs.csv has no row for {rid}")
        by_id = {r["run_id"]: r for r in rows}
        if "bigram" in by_id:
            bigram = float(by_id["bigram"]["best_val_loss"])
            gpt = [float(r["best_val_loss"]) for r in rows if r["run_id"] != "bigram"
                   and r["best_val_loss"] not in ("nan", "")]
            if gpt and min(gpt) > 0.9 * bigram:
                fail(f"best GPT ({min(gpt):.4f}) is not 10% below the bigram baseline ({bigram:.4f})")
        for rid in ids:
            if rid != "bigram":
                if not os.path.exists(os.path.join(root, "logs", f"{rid}.csv")):
                    fail(f"logs/{rid}.csv missing")
                if not os.path.exists(os.path.join(root, "configs", f"{rid}.json")):
                    fail(f"configs/{rid}.json missing")
                else:
                    _, lcols = read_csv(os.path.join(root, "logs", f"{rid}.csv")) if os.path.exists(
                        os.path.join(root, "logs", f"{rid}.csv")) else (None, LOG_COLS)
                    if lcols != LOG_COLS:
                        fail(f"logs/{rid}.csv columns differ: {lcols}")
        if len([i for i in ids if i != "bigram"]) < 8:
            fail("fewer than 8 training runs")

    git_path = os.path.join(root, "git_log.txt")
    if os.path.exists(git_path):
        text = open(git_path, encoding="utf-8", errors="replace").read()
        commits = re.findall(r"^commit [0-9a-f]{7,40}", text, re.M)
        days = set(re.findall(r"^Date:\s+(\d{4}-\d{2}-\d{2})", text, re.M))
        if len(commits) < 10:
            fail(f"git_log.txt has {len(commits)} commits (need >= 10)")
        if len(days) < 5:
            fail(f"git_log.txt covers {len(days)} different days (need >= 5)")

    pdf = os.path.join(root, "report.pdf")
    if os.path.exists(pdf):
        try:
            pages = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True,
                                                                     text=True).stdout).group(1))
            text = subprocess.run(["pdftotext", "-layout", pdf, "-"], capture_output=True, text=True).stdout
            warn(f"report.pdf has {pages} pages; the limit is 4 (appendix pages are free, so make sure "
                 f"the main text ends on page 4)") if pages > 4 else None
            first_line = next((l.strip() for l in text.splitlines() if l.strip()), "")
            if not re.match(r"^[A-Za-z]+(\s+[A-Za-z]+)+$", first_line):
                warn(f"first line of report.pdf should be your full name; found: {first_line!r}")
            if re.search(r"validation", text, re.I):
                warn("report.pdf still contains the word 'validation'; the homework wants 'holdout shard'")
            for q in ["R1", "R2", "R3", "R4", "R5"]:
                if q not in text:
                    warn(f"report.pdf does not mention {q}")
        except FileNotFoundError:
            warn("pdfinfo/pdftotext not installed: report.pdf was not inspected")

    ai = os.path.join(root, "ai_disclosure.md")
    if os.path.exists(ai):
        text = open(ai, encoding="utf-8").read()
        for part in "ABCDEF":
            if not re.search(rf"\b{part}\b", text):
                fail(f"ai_disclosure.md does not mention part {part}")
        if "[EDIT" in text:
            fail("ai_disclosure.md still contains [EDIT ...] markers - fill them in truthfully")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    check_code(args.root)
    check_results(args.root)
    for w in warnings:
        print("WARNING:", w)
    for p in problems:
        print("PROBLEM:", p)
    print(f"\n{len(problems)} problem(s), {len(warnings)} warning(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()