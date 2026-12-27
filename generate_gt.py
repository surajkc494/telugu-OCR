import os
import re
import random
import unicodedata

IMAGE_DIR  = "./images"
OUTPUT_DIR = "./semihastakshar/gt"
TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1
TEST_RATIO  = 0.1
SEED        = 42
IMAGE_EXTS  = {".png", ".jpg", ".jpeg"}

def extract_label(filename):
    """
    label_ID_NUM.jpg   -> label
    label _ID_NUM.jpg  -> label  (space before _ID)
    label_NUM.jpg      -> label
    """
    name = os.path.splitext(filename)[0]
    name = unicodedata.normalize('NFC', name).strip()
    name = re.sub(r'\s*_\d+$', '', name)  # remove _NUM
    name = re.sub(r'\s*_\d+$', '', name)  # remove _ID
    return name.strip()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Read all images, normalize unicode + strip spaces in filename, rename on disk
all_files = []
for f in os.listdir(IMAGE_DIR):
    ext = os.path.splitext(f)[1].lower()
    if ext not in IMAGE_EXTS:
        continue
    nfc = unicodedata.normalize('NFC', f.strip())
    if nfc != f:
        src = os.path.join(IMAGE_DIR, f)
        dst = os.path.join(IMAGE_DIR, nfc)
        if not os.path.exists(dst):
            os.rename(src, dst)
    all_files.append(nfc)

print(f"Found {len(all_files)} images")

# Sanity check: verify every file we collected actually exists
missing_check = [f for f in all_files if not os.path.exists(os.path.join(IMAGE_DIR, f))]
print(f"Files in list but not on disk: {len(missing_check)}")

# Sample extraction preview
print("\nSample label extraction:")
for f in sorted(all_files)[:10]:
    print(f"  {f!r:55s} -> {extract_label(f)!r}")

random.seed(SEED)
random.shuffle(all_files)

n       = len(all_files)
n_train = int(n * TRAIN_RATIO)
n_val   = int(n * VAL_RATIO)

splits = {
    "train": all_files[:n_train],
    "val":   all_files[n_train:n_train + n_val],
    "test":  all_files[n_train + n_val:]
}

for split_name, files in splits.items():
    gt_path = os.path.join(OUTPUT_DIR, f"gt_{split_name}.txt")
    with open(gt_path, "w", encoding="utf-8") as out:
        for fname in files:
            label = extract_label(fname)
            # fname is the ACTUAL filename on disk (after NFC normalization)
            # label is extracted from fname — never use label as filename
            out.write(f"{fname}\t{label}\n")
    print(f"  {split_name}: {len(files)} samples -> {gt_path}")

# Final verification: check gt vs disk
print("\nVerifying gt_train.txt against disk...")
on_disk = set(all_files)
with open(os.path.join(OUTPUT_DIR, "gt_train.txt"), encoding="utf-8") as f:
    lines = f.readlines()

bad = []
for line in lines:
    line = line.strip()
    if not line: continue
    fname = line.split('\t')[0]
    if fname not in on_disk:
        bad.append(fname)

print(f"Lines in gt_train : {len(lines)}")
print(f"Missing from disk : {len(bad)}")
if bad:
    print("Sample bad entries:")
    for b in bad[:10]:
        print(f"  {b!r}")
else:
    print("All filenames in gt_train.txt exist on disk!")