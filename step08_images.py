"""
step08_images.py  -  Stage 4b: link daytime images to 10 m segments and embed them
===================================================================================
Images and IRI labels both come from the SAME daytime survey run, so they are
aligned by construction: for each daytime 10 m segment ending at seg_end, the
image is the frame recorded at the START of the segment (the 10 m row whose
chainage is seg_end - 10). The camera faces forward, so that frame shows the
segment ahead.

Each linked image is cropped to the road surface, resized to 224 x 224, normalised
with the ImageNet mean/std and passed through pretrained EfficientNet-B0 with its
classifier removed -> 1,280 numbers per image. Embeddings are cached.

Input : output/class1_10m.parquet  (step 3: daytime 10 m rows with frame / image_path)
        the image files it points to
Output: output/image_links.csv            one row per daytime 10 m segment
        output/img_embeddings.parquet     image_path + img_0 ... img_1279 (cache)
        output/example_crop_1..3.png      full frame with crop box  |  model input

Run:   python step08_images.py      (first run downloads the EfficientNet-B0 weights, ~21 MB)
Needs: numpy, pandas, pyarrow, opencv-python, torch, torchvision
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")            # macOS: avoid OpenMP crash / oversubscription
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")    # macOS: allow torch + other libs' OpenMP

import time

import cv2
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
IN_10 = os.path.join(OUT_DIR, "class1_10m.parquet")
OUT_LINKS = os.path.join(OUT_DIR, "image_links.csv")
OUT_EMB = os.path.join(OUT_DIR, "img_embeddings.parquet")

CROP = (0.20, 0.60, 0.90, 1.00)      # (left, top, right, bottom) as fractions of width / height
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)     # ImageNet RGB mean
STD = np.array([0.229, 0.224, 0.225], np.float32)      # ImageNet RGB std
BATCH = 32
SEG = 10
CROP_VERSION = f"effnet_b0|crop={CROP}|size={IMG_SIZE}"  # cache is only reused for identical settings
N_EXAMPLES = 3


# ----------------------------------------------------------------------------
# 1. Link: segment ending at seg_end <- frame of the row at chainage seg_end - 10
# ----------------------------------------------------------------------------
def link_images(c10):
    rows = c10[["survey", "location", "lane", "chainage", "invalid", "frame", "image_path", "image_exists"]]
    start = rows.rename(columns={"chainage": "image_chainage", "frame": "image_frame"})
    start = start[["survey", "image_chainage", "image_frame", "image_path", "image_exists"]]
    seg = rows[["survey", "location", "lane", "chainage", "invalid"]].rename(columns={"chainage": "seg_end"})
    seg["image_chainage"] = seg.seg_end - SEG
    links = seg.merge(start, on=["survey", "image_chainage"], how="left", indicator=True)
    links["status"] = np.select(
        [links["_merge"] == "left_only",
         links.image_frame.isna(),
         ~links.image_exists.fillna(False).astype(bool)],
        ["no start row (first segment or gap)", "start row has no FRAME_FILENAME", "file not found"],
        default="linked")
    links["seg_valid"] = ~links.invalid.astype(bool)
    return links.drop(columns=["invalid", "image_exists", "_merge"]).sort_values(["survey", "seg_end"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# 2. Crop -> resize -> normalise
# ----------------------------------------------------------------------------
def read_crop(path):
    """Returns (full RGB image, 224x224 RGB crop) or (None, None) if unreadable."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)                # BGR, None if unreadable
    if img is None or img.size == 0:
        return None, None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    l, t, r, b = CROP
    crop = img[int(t * h):int(b * h), int(l * w):int(r * w)]
    crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return img, crop


def to_tensor(crop):
    x = (crop.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)                             # HWC -> CHW


def load_model():
    import torch
    import torchvision.models as tvm
    torch.set_num_threads(1)
    try:
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
    except Exception as ex:
        raise RuntimeError("Could not load the pretrained EfficientNet-B0 weights. The first run needs "
                           "internet to download them (~21 MB) into ~/.cache/torch. "
                           f"Original error: {ex}") from ex
    net.classifier = torch.nn.Identity()                    # remove the 1000-class head -> 1280 features
    return net.eval()


def embed(paths, cached):
    """Embed every path not already in the cache. Returns (new embeddings, unreadable paths)."""
    todo = [p for p in paths if p not in cached]
    if not todo:
        return pd.DataFrame(), []
    import torch
    net = None                                              # loaded only if a readable image needs it
    keys, embs, bad, bx, bk = [], [], [], [], []
    t0 = time.time()

    def flush():
        nonlocal net
        if net is None:
            net = load_model()
        with torch.no_grad():
            embs.append(net(torch.from_numpy(np.stack(bx))).numpy())
        keys.extend(bk)
        bx.clear(); bk.clear()

    for i, p in enumerate(todo, 1):
        _, crop = read_crop(p)
        if crop is None:
            bad.append(p)
            continue
        bx.append(to_tensor(crop)); bk.append(p)
        if len(bx) == BATCH:
            flush()
        if i % 500 == 0:
            print(f"   {i:,}/{len(todo):,} images  ({time.time() - t0:.0f} s)")
    if bx:
        flush()
    if not keys:
        return pd.DataFrame(), bad
    E = np.vstack(embs).astype(np.float32)
    new = pd.DataFrame(E, columns=[f"img_{i}" for i in range(E.shape[1])])
    new.insert(0, "image_path", keys)
    new.insert(1, "crop_version", CROP_VERSION)
    return new, bad


# ----------------------------------------------------------------------------
# 3. Example crops
# ----------------------------------------------------------------------------
def save_examples(paths):
    saved = []
    for p in paths:
        if len(saved) == N_EXAMPLES:
            break
        img, crop = read_crop(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        l, t, r, b = CROP
        full = img.copy()
        cv2.rectangle(full, (int(l * w), int(t * h)), (int(r * w) - 1, int(b * h) - 1), (255, 60, 60),
                      max(2, w // 300))
        scale = 448 / h                                       # show full frame and crop at the same height
        full = cv2.resize(full, (int(w * scale), 448), interpolation=cv2.INTER_AREA)
        big = cv2.resize(crop, (448, 448), interpolation=cv2.INTER_NEAREST)
        gap = np.full((448, 12, 3), 255, np.uint8)
        panel = np.hstack([full, gap, big])
        out = os.path.join(OUT_DIR, f"example_crop_{len(saved) + 1}.png")
        cv2.imwrite(out, cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        saved.append((out, p))
    return saved


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    if not os.path.exists(IN_10):
        raise FileNotFoundError(f"{IN_10} not found - run step03_class1.py first")
    c10 = pd.read_parquet(IN_10)
    links = link_images(c10)

    linked = links[links.status == "linked"]
    paths = list(dict.fromkeys(linked.image_path))           # unique, order kept

    cache = pd.read_parquet(OUT_EMB) if os.path.exists(OUT_EMB) else pd.DataFrame(columns=["image_path", "crop_version"])
    stale = cache.crop_version != CROP_VERSION
    if stale.any():
        print(f"[cache] dropping {int(stale.sum())} embeddings made with different crop/model settings")
        cache = cache[~stale]
    cached = set(cache.image_path)

    line = "-" * 80
    print(line)
    print("STAGE 4b - daytime images: link by position in the same run, embed with EfficientNet-B0")
    print(line)
    print(f"Embedding {len(paths) - len(cached & set(paths)):,} new images "
          f"({len(cached & set(paths)):,} already cached) ...")
    new, bad = embed(paths, cached)
    emb = pd.concat([cache, new], ignore_index=True) if len(new) else cache
    emb.to_parquet(OUT_EMB, index=False)

    bad = set(bad)
    links.loc[links.image_path.isin(bad), "status"] = "unreadable image"
    links["has_embedding"] = links.image_path.isin(set(emb.image_path))
    links.to_csv(OUT_LINKS, index=False)
    examples = save_examples([p for p in paths if p not in bad][:: max(1, len(paths) // N_EXAMPLES)])

    # ---------------- printed summary ----------------
    n, nv = len(links), int(links.seg_valid.sum())
    ok = links.status == "linked"
    print(f"Daytime 10 m segments            : {n:,} ({nv:,} with a valid IRI label)")
    print(f"  with a linked, readable image  : {int(ok.sum()):,} ({100 * ok.mean():.1f}%)  "
          f"| valid-label segments with image: {int((ok & links.seg_valid).sum()):,} "
          f"({100 * (ok & links.seg_valid).sum() / max(nv, 1):.1f}%)")
    for s, k in links.status.value_counts().items():
        if s != "linked":
            print(f"  {s:31s}: {k:,}")
    print(f"Unreadable image files           : {len(bad):,}")
    print(f"Embeddings in cache              : {len(emb):,} x {sum(c.startswith('img_') for c in emb.columns)} "
          f"({len(new):,} new this run)")
    print("\nPer daytime run:")
    per = links.groupby("survey").agg(segments=("seg_end", "size"), linked=("status", lambda s: (s == "linked").sum()))
    per["linked%"] = (100 * per.linked / per.segments).round(1)
    print(per.to_string())
    print(line)
    print(f"Saved {OUT_LINKS}")
    print(f"Saved {OUT_EMB}")
    for out, p in examples:
        print(f"Saved {out}   <- {os.path.basename(p)}  (left: full frame + crop box, right: model input)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()
