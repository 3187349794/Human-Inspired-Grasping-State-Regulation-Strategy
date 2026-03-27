"""
Extract metadata from the Amazon EMMa dataset (FDD format).
Filters graspable objects (ASIN starting with 'B', mass < 3kg)
and exports asin, mass, and 182-dim material vectors to CSV.
"""

import os
import pandas as pd
from tqdm import tqdm
from freeze_dried_data import FDD

# === Configuration ===
WORK_DIR = os.getcwd()
DATA_PATH = os.path.join(WORK_DIR, 'EMMa_v1.1.fdd')
SPLITS_PATH = os.path.join(WORK_DIR, 'splits_v1.1.fdd')
OUTPUT_CSV = os.path.join(WORK_DIR, 'emma_metadata.csv')

TARGET_TOTAL = 360000
MASS_LIMIT_LBS = 6.62  # ~3 kg


def main():
    print(f"[Extract] Target: {TARGET_TOTAL} samples")

    # Check existing data for incremental extraction
    existing_asins = set()
    if os.path.exists(OUTPUT_CSV):
        df_exist = pd.read_csv(OUTPUT_CSV)
        existing_asins = set(df_exist['asin'].astype(str))
        print(f"  Existing samples: {len(existing_asins)}")

    current_count = len(existing_asins)
    if current_count >= TARGET_TOTAL:
        print(f"  Already have {current_count} samples. Done.")
        return

    needed = TARGET_TOTAL - current_count
    print(f"  Need to extract: {needed}")

    # Load FDD dataset
    splits = FDD(SPLITS_PATH, read_only=True)
    train_ids = splits['Train'] if 'Train' in splits else splits.get('train', [])
    dataset = FDD(DATA_PATH, read_only=True)

    new_data = []
    pbar = tqdm(total=needed, desc="Extracting")

    for asin in train_ids:
        if len(new_data) >= needed:
            break

        str_asin = str(asin)
        if str_asin in existing_asins:
            continue

        try:
            if asin in dataset:
                item = dataset[asin]

                # Filter: ASIN starts with 'B' (non-book), has mass and materials
                if (str_asin.startswith('B') and
                        'mass' in item and item['mass'] is not None and
                        'materials' in item):

                    mass_val = float(item['mass'])
                    if 0 < mass_val <= MASS_LIMIT_LBS:
                        mat_vec = item['materials']
                        if hasattr(mat_vec, 'tolist'):
                            mat_vec = mat_vec.tolist()

                        new_data.append({
                            'asin': str_asin,
                            'mass': mass_val,
                            'materials': str(mat_vec),
                            'title': str(item.get('title', ''))[:50]
                        })
                        pbar.update(1)
        except Exception:
            continue

    pbar.close()
    splits.close()
    dataset.close()

    # Save results (append mode)
    if new_data:
        df_new = pd.DataFrame(new_data)
        if os.path.exists(OUTPUT_CSV):
            df_new.to_csv(OUTPUT_CSV, mode='a', header=False, index=False)
        else:
            df_new.to_csv(OUTPUT_CSV, index=False)
        print(f"  Saved {len(df_new)} new samples. Total: {current_count + len(df_new)}")
    else:
        print("  No new qualifying samples found.")


if __name__ == "__main__":
    main()
