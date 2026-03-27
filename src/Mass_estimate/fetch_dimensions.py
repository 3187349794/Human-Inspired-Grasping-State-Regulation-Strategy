"""
Extract 3D bounding box dimensions (L, W, H) from the EMMa FDD dataset.
Converts dimensions to centimeters and computes approximate volume V = L * W * H.
"""

import os
import re
import pandas as pd
from tqdm import tqdm
from freeze_dried_data import FDD

# === Configuration ===
WORK_DIR = os.getcwd()
DATA_PATH = os.path.join(WORK_DIR, 'EMMa_v1.1.fdd')
INPUT_CSV = os.path.join(WORK_DIR, 'emma_ready.csv')
OUTPUT_CSV = os.path.join(WORK_DIR, 'emma_with_dimensions.csv')


def parse_dimensions(dim_str):
    """
    Parse a dimension string (e.g., '7.5 x 2.3 x 1.0 inches') into [L, W, H] in cm.
    Returns sorted [L, W, H] descending, or None if parsing fails.
    """
    if not isinstance(dim_str, str):
        return None
    nums = re.findall(r"[\d.]+", dim_str)
    if len(nums) < 3:
        return None
    try:
        dims = [float(x) for x in nums[:3]]
        scale = 1.0 if 'cm' in dim_str.lower() else 2.54  # Default: inches
        dims = [d * scale for d in dims]
        return sorted(dims, reverse=True)
    except (ValueError, TypeError):
        return None


def main():
    print("[Dimensions] Extracting bounding box dimensions from FDD")

    if not os.path.exists(INPUT_CSV):
        print(f"  Error: {INPUT_CSV} not found")
        return

    df = pd.read_csv(INPUT_CSV)
    dataset = FDD(DATA_PATH, read_only=True)

    # Auto-detect dimension field name
    dim_keys = []
    for asin in df['asin']:
        if asin in dataset:
            item = dataset[asin]
            dim_keys = [k for k in item.keys() if 'dim' in k.lower()]
            if dim_keys:
                print(f"  Detected dimension field(s): {dim_keys}")
            break

    fallback_keys = ['item_dimensions', 'product_dimensions', 'dimensions', 'package_dimensions']
    priority_keys = dim_keys if dim_keys else fallback_keys

    # Batch extraction
    dimensions = []
    valid_indices = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting"):
        asin = row['asin']
        try:
            if asin in dataset:
                item = dataset[asin]
                dim_str = None
                for k in priority_keys:
                    if k in item and item[k]:
                        dim_str = str(item[k])
                        break

                if dim_str:
                    dims = parse_dimensions(dim_str)
                    if dims:
                        dimensions.append(dims)
                        valid_indices.append(idx)
        except Exception:
            continue

    dataset.close()

    if not dimensions:
        print("  Error: No valid dimensions extracted.")
        return

    df_clean = df.loc[valid_indices].copy()
    dims_df = pd.DataFrame(dimensions, columns=['L_cm', 'W_cm', 'H_cm'], index=df_clean.index)
    final_df = pd.concat([df_clean, dims_df], axis=1)
    final_df = final_df[(final_df['L_cm'] > 0) & (final_df['W_cm'] > 0) & (final_df['H_cm'] > 0)]

    final_df.to_csv(OUTPUT_CSV, index=False)
    print(f"  Done. Extracted {len(final_df)} / {len(df)} samples -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
