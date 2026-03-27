"""
Download product images from Amazon by ASIN.
Supports incremental downloading and multi-threaded fetching.
"""

import os
import time
import random
import pandas as pd
import requests
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# === Configuration ===
WORK_DIR = os.getcwd()
INPUT_CSV = os.path.join(WORK_DIR, 'emma_metadata.csv')
OUTPUT_CSV = os.path.join(WORK_DIR, 'emma_ready.csv')
IMAGE_DIR = os.path.join(WORK_DIR, 'images')

MAX_WORKERS = 32

USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36',
]


def _get_headers():
    return {
        'User-Agent': random.choice(USER_AGENTS),
        'Referer': 'https://www.amazon.com/'
    }


def _download_one(row):
    """Attempt to download the image for a single ASIN from multiple URL templates."""
    asin = row['asin']
    save_path = os.path.join(IMAGE_DIR, f"{asin}.jpg")

    urls = [
        f"https://ws-na.amazon-adsystem.com/widgets/q?_encoding=UTF8"
        f"&ASIN={asin}&Format=_SL500_&ID=AsinImage&MarketPlace=US"
        f"&ServiceVersion=20070822&WS=1",
        f"http://images.amazon.com/images/P/{asin}.01._SCLZZZZZZZ_.jpg",
        f"https://m.media-amazon.com/images/P/{asin}.01.jpg",
    ]

    for url in urls:
        try:
            time.sleep(random.uniform(0.01, 0.1))
            resp = requests.get(url, headers=_get_headers(), timeout=5)
            if resp.status_code == 200 and len(resp.content) > 1500:
                with open(save_path, 'wb') as f:
                    f.write(resp.content)
                return asin, save_path, "success"
        except Exception:
            pass

    return asin, None, "fail"


def main():
    print("[Download] Incremental image download")

    if not os.path.exists(INPUT_CSV):
        print(f"  Error: {INPUT_CSV} not found")
        return
    os.makedirs(IMAGE_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_CSV)
    print(f"  Total entries: {len(df)}")

    # Scan local files to skip already-downloaded images
    existing_files = set(os.listdir(IMAGE_DIR))

    tasks_to_run = []
    cached_results = []

    for _, row in df.iterrows():
        asin = row['asin']
        if f"{asin}.jpg" in existing_files:
            cached_results.append({'asin': asin, 'local_path': os.path.join(IMAGE_DIR, f"{asin}.jpg")})
        else:
            tasks_to_run.append(row)

    print(f"  Skipped (already exist): {len(cached_results)}")
    print(f"  To download: {len(tasks_to_run)}")

    if tasks_to_run:
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_download_one, row): row for row in tasks_to_run}
            for future in tqdm(futures, total=len(tasks_to_run), desc="Downloading"):
                asin, path, status = future.result()
                if status == "success":
                    cached_results.append({'asin': asin, 'local_path': path})

    # Merge download results with metadata
    if cached_results:
        final_df = pd.DataFrame(cached_results)
        final_merged = df.merge(final_df, on='asin', how='inner')
        final_merged.to_csv(OUTPUT_CSV, index=False)
        print(f"  Done. Valid samples: {len(final_merged)}")


if __name__ == "__main__":
    main()
