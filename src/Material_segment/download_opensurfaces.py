"""
Download images from the OpenSurfaces dataset and generate pixel-level
material segmentation masks.

The script reads OpenSurfaces JSON annotations, filters shapes by material
category using a two-level blacklist strategy, and renders triangle-mesh
annotations into semantic masks with 8 classes:
  0: Background, 1: Wood, 2: Metal, 3: Ceramic,
  4: Plastic, 5: Glass, 6: Fabric, 7: Paper
"""

import json
import os
import requests
from PIL import Image, ImageDraw
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# === Configuration ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_DIR = os.path.join(BASE_DIR, "opensurfaces")
OUTPUT_DIR = os.path.join(BASE_DIR, "raw_data")
IMG_DIR = os.path.join(OUTPUT_DIR, "images")
MASK_DIR = os.path.join(OUTPUT_DIR, "masks")

PHOTO_JSON = os.path.join(JSON_DIR, 'photos.photo.json')
SHAPE_JSON = os.path.join(JSON_DIR, 'shapes.materialshape.json')
SUBSTANCE_JSON = os.path.join(JSON_DIR, 'shapes.shapesubstance.json')
NAME_JSON = os.path.join(JSON_DIR, 'shapes.shapename.json')

MAX_WORKERS = 8

# --- Material mapping: substance keywords -> 7 material classes ---
MATERIAL_MAPPING = {
    "Wood":    ["wood"],
    "Metal":   ["metal"],
    "Ceramic": ["ceramic", "tile"],
    "Plastic": ["plastic - clear", "plastic - opaque", "rubber/latex"],
    "Glass":   ["glass"],
    "Fabric":  ["fabric/cloth", "leather"],
    "Paper":   ["paper/tissue", "paper towel/tissue", "cardboard"],
}

# --- Global blacklist: non-graspable objects and scenes ---
GLOBAL_BLACKLIST = [
    "tree", "plant", "leaf", "grass", "flower", "ground", "earth",
    "soil", "sky", "water", "building", "wall", "floor", "ceiling",
    "road", "sidewalk", "person", "human", "face", "food", "fruit",
    "vegetable",
]

# --- Per-class blacklist: objects unlikely to represent the material ---
SPECIFIC_BLACKLIST = {
    "Wood":    ["plate", "handle", "curtain", "sink", "vase",
                "window blinds", "exhaust hood/range hood"],
    "Metal":   ["curtain", "vase", "mug", "table"],
    "Ceramic": ["drawer", "cabinet/cupboard", "handle", "sink", "vase",
                "mug", "kettle/teapot", "column/support", "i can't tell",
                "plant", "painting/poster/picture frame"],
    "Plastic": ["window blinds", "i can't tell", "wall", "unknown",
                "not on list", "mat/rug - removable", "bracelet",
                "tire", "chair"],
    "Glass":   ["plate", "door"],
    "Fabric":  ["plate", "bed/bed frame", "cabinet/cupboard",
                "television/monitor", "table"],
    "Paper":   ["unknown", "food", "cabinet/cupboard", "i can't tell",
                "cutting board", "plate", "towel", "cup",
                "ornament/sculpture"],
}


# ---------------------------------------------------------------------------
# Geometry parsing
# ---------------------------------------------------------------------------
def _parse_vertices(vertices_str, width, height):
    """Parse comma-separated normalized vertex coordinates to pixel coords."""
    vals = [float(x) for x in vertices_str.split(',')]
    return [(int(vals[i] * width), int(vals[i + 1] * height))
            for i in range(0, len(vals), 2)]


def _parse_triangles(triangles_str):
    """Parse comma-separated triangle indices into (i, j, k) tuples."""
    s = [int(t) for t in triangles_str.split(',')]
    return list(zip(s[::3], s[1::3], s[2::3]))


# ---------------------------------------------------------------------------
# Per-photo processing
# ---------------------------------------------------------------------------
def _process_photo(photo_data, relevant_shapes, class_map):
    """Download one photo (if needed) and render its material mask."""
    photo_id = photo_data['pk']
    rel_path = photo_data['fields']['image_orig']
    img_url = f"http://labelmaterial.s3.amazonaws.com/{rel_path}"

    img_path = os.path.join(IMG_DIR, f"{photo_id}.jpg")
    mask_path = os.path.join(MASK_DIR, f"{photo_id}.png")

    # Download image if not cached
    if not os.path.exists(img_path):
        try:
            resp = requests.get(img_url, headers={'User-Agent': 'Mozilla/5.0'},
                                timeout=20)
            if resp.status_code != 200:
                return
            with open(img_path, 'wb') as f:
                f.write(resp.content)
        except Exception:
            return

    # Generate mask from triangle-mesh annotations
    try:
        with Image.open(img_path) as img:
            img.verify()
        with Image.open(img_path) as img:
            w, h = img.size
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(img_path)

            mask = Image.new('L', (w, h), 0)
            draw = ImageDraw.Draw(mask)
            has_shape = False

            for shape in relevant_shapes:
                if shape['pk'] not in class_map:
                    continue
                class_idx = class_map[shape['pk']]
                points = _parse_vertices(shape['fields']['vertices'], w, h)
                triangles = _parse_triangles(shape['fields']['triangles'])

                for tri in triangles:
                    try:
                        poly = [points[tri[0]], points[tri[1]], points[tri[2]]]
                        draw.polygon(poly, fill=class_idx, outline=class_idx)
                        has_shape = True
                    except IndexError:
                        pass

            if has_shape:
                mask.save(mask_path)
            else:
                os.remove(img_path)

    except Exception:
        if os.path.exists(img_path):
            try:
                os.remove(img_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(MASK_DIR, exist_ok=True)

    print("[Download] Loading OpenSurfaces JSON annotations...")
    photos = json.load(open(PHOTO_JSON, 'r', encoding='utf-8'))
    shapes = json.load(open(SHAPE_JSON, 'r', encoding='utf-8'))
    substances = json.load(open(SUBSTANCE_JSON, 'r', encoding='utf-8'))
    names = json.load(open(NAME_JSON, 'r', encoding='utf-8'))

    sub_id_to_name = {item['pk']: item['fields']['name'] for item in substances}
    name_id_to_name = {item['pk']: item['fields']['name'] for item in names}

    # Filter shapes by material class and blacklists
    print("[Download] Filtering shapes...")
    valid_shapes = {}  # shape_pk -> class_index (1-7)
    stats = {k: 0 for k in MATERIAL_MAPPING}

    for s in shapes:
        sub_name = sub_id_to_name.get(s['fields']['substance'], "Unknown")
        obj_name = name_id_to_name.get(s['fields']['name'], "Unknown")
        full_desc = f"{sub_name} {obj_name}".lower()

        # Global blacklist
        if any(bad in full_desc for bad in GLOBAL_BLACKLIST):
            continue

        # Match material class
        matched = None
        for target, keywords in MATERIAL_MAPPING.items():
            if any(kw in sub_name.lower() for kw in keywords):
                matched = target
                break
        if matched is None:
            continue

        # Per-class blacklist
        if matched in SPECIFIC_BLACKLIST:
            if any(bad in obj_name.lower() for bad in SPECIFIC_BLACKLIST[matched]):
                continue

        valid_shapes[s['pk']] = list(MATERIAL_MAPPING.keys()).index(matched) + 1
        stats[matched] += 1

    print("  Filtered shape counts:")
    for k, v in stats.items():
        print(f"    {k}: {v}")

    # Group shapes by photo
    photo_to_shapes = {}
    for s in shapes:
        if s['pk'] in valid_shapes:
            pid = s['fields']['photo']
            photo_to_shapes.setdefault(pid, []).append(s)

    target_photos = [p for p in photos if p['pk'] in photo_to_shapes]
    print(f"  Photos to process: {len(target_photos)}")

    # Multi-threaded download and mask generation
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(_process_photo, p, photo_to_shapes[p['pk']], valid_shapes)
            for p in target_photos
        ]
        for i in tqdm(range(len(futures)), desc="Processing"):
            futures[i].result()

    print("  Done.")


if __name__ == '__main__':
    main()
