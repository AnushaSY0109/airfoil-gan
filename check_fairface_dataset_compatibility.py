from pathlib import Path
import os

DATASET_ROOT = Path("/Users/anushayella/Downloads/FairFace Race")

print("DATASET_ROOT exists:", DATASET_ROOT.exists())
print("DATASET_ROOT:", DATASET_ROOT)

if DATASET_ROOT.exists():
    print("\nTop-level contents:")
    print(os.listdir(DATASET_ROOT))

    for sub in ["train", "val", "train_aligned", "val_aligned"]:
        p = DATASET_ROOT / sub
        print(f"\n{sub} exists:", p.exists())
        if p.exists():
            print(f"{sub} subfolders:", os.listdir(p)[:10])