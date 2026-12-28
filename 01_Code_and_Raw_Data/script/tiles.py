"""原版 01caijian 的虚拟图块。运行本文件生成索引，不抽样、不划分训练与验证。

网格按 [y, x] 存放。原脚本编号从 1 开始，先固定 x 再递增 y。
每张切片的 NPZ 保留 reference（原始类型，-1 未匹配）和 rejected（原五点法）。
read_labels(row) 将五点排除标为 -2。只允许从非负位置读取 JPEG。
"""
import csv
import hashlib
import json
import time
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

if __package__:
    from .paths import ROOT, SAMPLES_FILE, TILES_DIR, WORK
else:
    from paths import ROOT, SAMPLES_FILE, TILES_DIR, WORK

SIZE = 45
OFFSETS = ((22, 22), (11, 11), (33, 11), (11, 33), (33, 33))
# 直接取自旧 type_ref.xlsx，OpenCV BGR 顺序。两种假栅栏颜色均为 7。
PALETTE = {
    (247, 209, 67): 0, (0, 102, 255): 1, (208, 5, 210): 2,
    (166, 143, 33): 3, (0, 51, 255): 4, (5, 5, 5): 5,
    (255, 255, 255): 6, (170, 208, 6): 7, (209, 4, 6): 7,
}
CT_COLOR = (4, 208, 5)
CT = {"Classical": 8, "Mesenchymal": 9, "Neural": 10, "Proneural": 11}
NAMES = ("PNZ", "HBV", "IT", "LE", "MVP", "NE", "BG", "PAN_PNN",
         "CT_Classical", "CT_Mesenchymal", "CT_Neural", "CT_Proneural")
SCHEMA = "01-legacy-45-v1"


def physical(row):
    """Resolve a roster row to the exact key recorded in the submitted tile grid."""
    r = dict(row)
    role = r["split"]
    group = {"rawdata": "Development", "LOPO": "Holdout"}[role]
    patient, ident = r["patient"], r["image_id"]
    if (not ident.isdigit() or not patient.startswith("W") or not patient[1:].isdigit()
            or Path(r["block"]).name != r["block"] or not r["block"].startswith(patient+"-")
            or r["ct_subtypes"] not in CT or int(r["used_in_fit"]) != int(role == "rawdata")):
        raise ValueError("Invalid manifest entry "+ident)
    key = f"{group}/{patient}/{ident}"
    if r.pop("storage_split") != key:
        raise ValueError("Grid folder mismatch "+ident)
    r["split"] = key
    for k in ("replaces", "previous", "outcome_selected", "used_in_fit", "review_replacement"):
        del r[k]
    for k, suffix in (("he", "HE"), ("anno", "anno")):
        expected = Path("data", "Raw_images", group, patient, r["sample"]+"_"+suffix+".jpg")
        if Path(r["sample"]).name != r["sample"] or Path(r[k]) != expected:
            raise ValueError("Image path mismatch "+r[k])
    return r


def samples(source=SAMPLES_FILE):
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # A block can have several sections. image_id uniquely identifies each grid.
    if not rows or any(len({r[k] for r in rows}) != len(rows) for k in ("image_id", "sample")):
        raise ValueError("Empty or duplicate section list")
    groups = {}
    for r in rows:
        if groups.setdefault(r["patient"], r["split"]) != r["split"]:
            raise ValueError("Patient in both cohorts "+r["patient"])
    return [physical(r) for r in rows]


def _read(r, key):
    # 兼容 Windows 中文路径，校验的正是将要解码的字节。
    buf = np.fromfile(ROOT / r[key], dtype=np.uint8)
    if hashlib.sha256(buf).hexdigest() != r[key + "_sha256"]:
        raise ValueError("图像校验失败 " + r[key])
    a = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if a is None or a.shape != (int(r["height"]), int(r["width"]), 3):
        raise ValueError("图像尺寸不符 " + r[key])
    return a


def _shape(r):
    return int(r["height"]) // SIZE, int(r["width"]) // SIZE


def _reference(anno, subtype):
    h, w = anno.shape[0] // SIZE, anno.shape[1] // SIZE
    center = anno[22:h*SIZE:SIZE, 22:w*SIZE:SIZE].copy()
    ref = np.full((h, w), -1, dtype=np.int8)
    for color, label in (PALETTE | {CT_COLOR: CT[subtype]}).items():
        ref[np.all(center == np.asarray(color, dtype=np.uint8), axis=2)] = label
    return ref


def _reject(he, ref):
    # 逐项对应旧 should_process_image 的实际布尔表达式，包括恰好等于 240。
    h, w = ref.shape
    any_dark = np.zeros_like(ref, dtype=bool)
    all_light = np.ones_like(ref, dtype=bool)
    for y, x in OFFSETS:
        p = he[y:h*SIZE:SIZE, x:w*SIZE:SIZE]
        any_dark |= np.all(p <= 240, axis=2)
        all_light &= np.all(p >= 240, axis=2)
    return (ref >= 0) & np.where(ref == 6, any_dark, all_light)


def index_path(r):
    return TILES_DIR / r["split"] / (r["block"] + ".npz")


def _key(r):
    return json.dumps([SCHEMA, r], sort_keys=True, separators=(",", ":"))


def _load(r):
    with np.load(index_path(r), allow_pickle=False) as f:
        if str(f["key"]) != _key(r):
            raise ValueError("切片索引与清单不符 " + r["block"])
        ref, reject = f["reference"], f["rejected"]
    if (ref.shape != _shape(r) or ref.dtype != np.int8 or reject.dtype != bool
            or reject.shape != ref.shape or ref.min() < -1 or ref.max() > 11
            or np.any(reject & (ref < 0))):
        raise ValueError("切片索引损坏 " + r["block"])
    return ref, reject


def build_slide(r, output=None):
    # 顺序解码，在打开 H&E 前释放整张蒙版。右侧和下侧不足 45 像素的边条不编号。
    ref = _reference(_read(r, "anno"), r["ct_subtypes"])
    reject = _reject(_read(r, "he"), ref)
    path = output or index_path(r)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, key=_key(r), reference=ref, rejected=reject)
    tmp.replace(path)
    if output is not None:
        a, b = _load(r)
        if not np.array_equal(ref, a) or not np.array_equal(reject, b):
            raise ValueError("Rebuilt grid changed "+r["image_id"])
    return summarize(r)


def summarize(r):
    ref, reject = _load(r)
    counts = np.bincount(ref[(ref >= 0) & ~reject], minlength=12)
    stats = {k: r[k] for k in ("split", "patient", "block", "image_id", "ct_subtypes")}
    stats.update(grid_w=ref.shape[1], grid_h=ref.shape[0], total=ref.size,
                 unmatched=int((ref < 0).sum()), rejected=int(reject.sum()), kept=int(counts.sum()),
                 index=index_path(r).relative_to(ROOT).as_posix())
    stats.update(zip(NAMES, map(int, counts)))
    return stats


def cached_summary(r):
    """复用前检查索引、清单及两张源图。原图变动时禁止沿用旧标签。"""
    try:
        stat = summarize(r)
    except (FileNotFoundError, BadZipFile, EOFError, KeyError, ValueError):
        return None
    for key in ("anno", "he"):
        with (ROOT / r[key]).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != r[key + "_sha256"]:
                raise ValueError("图像校验失败 " + r[key])
    return stat


def read_labels(r):
    """保留原坐标，仅非负值可用。旧编号对应的顺序为 read_labels(r).T.ravel()。"""
    ref, reject = _load(r)
    ref[reject] = -2
    return ref


def iter_jpegs(r, numbers=None):
    """按片读取一次原图，逐个返回 (旧文件名, 标签, JPEG 字节)。numbers 为旧编号序列。"""
    labels = read_labels(r)
    h = labels.shape[0]
    flat = labels.T.ravel()
    if numbers is None:
        numbers = np.flatnonzero(flat >= 0) + 1
    else:
        numbers = np.asarray(numbers)
        if numbers.size == 0:
            return
        if (numbers.ndim != 1 or numbers.dtype.kind not in "iu" or
                numbers.min() < 1 or numbers.max() > flat.size or np.any(flat[numbers-1] < 0)):
            raise ValueError("包含越界、未匹配或已排除的图块编号")
    if not numbers.size:
        return
    he = _read(r, "he")
    for n in numbers:
        n = int(n)
        x, y = divmod(n - 1, h)
        patch = he[y*SIZE:(y+1)*SIZE, x*SIZE:(x+1)*SIZE]
        # 不跳过原 cv2.imwrite 的 JPEG 有损编码，保持旧 PIL 入口的实际像素。
        ok, buf = cv2.imencode(".jpg", patch)
        if not ok:
            raise OSError(f"JPEG 编码失败 {r['block']} {n}")
        yield f"{r['block']}_HE_{n:04d}.jpg", int(flat[n-1]), buf.tobytes()


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Regenerate grids under the output directory and compare")
    args = parser.parse_args()
    rows = samples()
    start = time.perf_counter()
    stats = []
    reused = 0
    for i, row in enumerate(rows, 1):
        if args.rebuild:
            stat = build_slide(row, WORK / "tiles" / index_path(row).relative_to(TILES_DIR))
        elif (stat := cached_summary(row)) is None:
            raise ValueError("Invalid supplied grid: "+row["image_id"])
        else:
            reused += 1
        stats.append(stat)
        print(f"{i}/{len(rows)} {row['block']} {stat['kept']}/{stat['total']} "
              f"{time.perf_counter()-start:.1f}s", flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "tile_summary.csv"
    tmp = path.with_suffix(".tmp.csv")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=stats[0])
        writer.writeheader()
        writer.writerows(stats)
    tmp.replace(path)
    print(f"完成 {sum(s['kept'] for s in stats):,} 个可用图块，复用 {reused} 张，耗时 {time.perf_counter()-start:.2f}s")


if __name__ == "__main__":
    main()
