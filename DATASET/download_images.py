import json
import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# ==========================
# Configuration
# ==========================
JSON_FILE = "PatentDesc-355k.json"
SAVE_DIR = "images"
MAX_WORKERS = 32  # Try 16, 32, or 64

os.makedirs(SAVE_DIR, exist_ok=True)

# ==========================
# Load JSON
# ==========================
with open(JSON_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# Existing image IDs (without extension)
existing = {
    os.path.splitext(filename)[0]
    for filename in os.listdir(SAVE_DIR)
}

session = requests.Session()


def download_image(item):
    img_id, info = item

    # Skip if already downloaded
    if img_id in existing:
        return None

    url = info["image_url"]

    # Get extension from URL
    ext = os.path.splitext(url.split("?")[0])[1]
    if ext.lower() not in [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"]:
        ext = ".png"

    filepath = os.path.join(SAVE_DIR, f"{img_id}{ext}")

    try:
        response = session.get(url, timeout=20)
        response.raise_for_status()

        with open(filepath, "wb") as f:
            f.write(response.content)

        return None

    except Exception as e:
        return (img_id, url, str(e))


failed = []

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = [
        executor.submit(download_image, item)
        for item in data.items()
    ]

    for future in tqdm(as_completed(futures), total=len(futures), desc="Downloading"):
        result = future.result()
        if result is not None:
            failed.append(result)

print(f"\nTotal entries      : {len(data)}")
print(f"Already existing   : {len(existing)}")
print(f"Downloaded         : {len(data) - len(existing) - len(failed)}")
print(f"Failed             : {len(failed)}")

if failed:
    with open("failed_downloads.txt", "w", encoding="utf-8") as f:
        for img_id, url, err in failed:
            f.write(f"{img_id}\t{url}\t{err}\n")

    print("Failed downloads saved to failed_downloads.txt")