import argparse
import os
import re
import shutil
import subprocess
import sys
import zipfile

FILES = ["tokenizer.py", "model.py", "train.py", "bigram.py", "generate.py", "tokenizer.json",
         "runs.csv", "samples.txt", "git_log.txt", "report.pdf", "ai_disclosure.md"]
DIRS = ["configs", "logs"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help='e.g. "Aysel Mammadli" (Latin letters only)')
    args = parser.parse_args()

    parts = args.name.split()
    if len(parts) < 2 or not all(re.fullmatch(r"[A-Za-z]+", p) for p in parts):
        sys.exit("name must be first name + surname in Latin letters a-z only (no ə ş ç ğ ı ö ü)")
    folder = "HW1_" + "_".join(parts)

    with open("git_log.txt", "w", encoding="utf-8") as f:
        subprocess.run(["git", "log", "--stat", "--date=iso"], stdout=f, check=True)

    if subprocess.run([sys.executable, "tools/check_submission.py"]).returncode != 0:
        sys.exit("fix the problems above first (nothing was zipped)")

    out = os.path.join("dist", folder)
    shutil.rmtree("dist", ignore_errors=True)
    os.makedirs(out)
    for name in FILES:
        shutil.copy(name, out)
    for d in DIRS:
        shutil.copytree(d, os.path.join(out, d))

    zip_path = os.path.join("dist", folder + ".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(out):
            for fn in files:
                full = os.path.join(base, fn)
                z.write(full, os.path.relpath(full, "dist"))
    print("created", zip_path)


if __name__ == "__main__":
    main()