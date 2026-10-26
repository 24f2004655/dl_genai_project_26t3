import subprocess
import csv
import io
import os
import time

COMPETITION = "industrial-surface-defect-detection"
OUTPUT_DIR = r"D:\DLGenAI_project\dataset_1\train"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_files():
    """Get all competition file names using Kaggle CLI pagination."""

    all_files = []
    page_token = None

    while True:
        cmd = [
            "kaggle",
            "competitions",
            "files",
            COMPETITION,
            "--page-size", "200",
            "-v",
            "-q"
        ]

        if page_token:
            cmd += ["--page-token", page_token]

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:
            print(result.stderr)
            raise RuntimeError("Kaggle file listing failed.")

        output = result.stdout

        lines = output.splitlines()

        # Find the CSV header
        header_index = None

        for i, line in enumerate(lines):
            if line.startswith("name,") or line.startswith("name "):
                header_index = i
                break

        if header_index is not None:
            data = "\n".join(lines[header_index:])

            try:
                reader = csv.DictReader(io.StringIO(data))

                for row in reader:
                    if row.get("name"):
                        all_files.append(row["name"])
            except Exception:
                pass

        # Look for the next page token
        page_token = None

        for line in lines:
            if line.startswith("Next Page Token"):
                page_token = line.split("=", 1)[1].strip()
                break

        if not page_token:
            break

        print(f"Collected {len(all_files)} files...")

    return all_files


print("Getting Kaggle file list...")

files = get_files()

print(f"\nTotal files found: {len(files)}")

train_files = [
    f for f in files
    if f.startswith("public/train/")
    and f.lower().endswith(".jpg")
]

print(f"Training images found: {len(train_files)}")


if not train_files:
    raise RuntimeError("No training images found.")


print("\nStarting download...\n")


for i, filename in enumerate(train_files, 1):

    local_filename = os.path.basename(filename)
    local_path = os.path.join(OUTPUT_DIR, local_filename)

    # Skip files already downloaded
    if os.path.exists(local_path):
        print(f"[{i}/{len(train_files)}] EXISTS {local_filename}")
        continue

    print(f"[{i}/{len(train_files)}] {local_filename}")

    result = subprocess.run([
        "kaggle",
        "competitions",
        "download",
        COMPETITION,
        "-f",
        filename,
        "-p",
        OUTPUT_DIR,
        "-q"
    ])

    if result.returncode != 0:
        print(f"FAILED: {filename}")

    time.sleep(0.05)


print("\nDone.")
print(f"Images saved to:\n{OUTPUT_DIR}")