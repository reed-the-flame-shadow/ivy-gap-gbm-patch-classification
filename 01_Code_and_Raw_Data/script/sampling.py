"""三档共用的随机图块清单。只在 rawdata 内按类别随机划分，不读取 LOPO 图像。"""
import csv
import hashlib
import json
import random

import numpy as np

if __package__:
    from . import tiles
    from .paths import COHORT_DIR, SAMPLES_FILE, WORK
else:
    import tiles
    from paths import COHORT_DIR, SAMPLES_FILE, WORK

BASE = COHORT_DIR
SEED = 42
SIZES = (5000, 10000, 20000)
VALID = 1000
HOLDOUT = {"W13", "W21", "W27", "W48"}
FILE = BASE / "indices.npz"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tissue(r):
    # 组织块字段仅用于追踪图块来源。
    return r["block"].split(".", 1)[0]


def development(source=SAMPLES_FILE):
    rows = tiles.samples(source)
    dev = [r for r in rows if r["split"].startswith("Development/")]
    test = [r for r in rows if r["split"].startswith("Holdout/")]
    patients = {r["patient"] for r in dev}
    if (len(test) != 18 or {r["patient"] for r in test} != HOLDOUT or
            len(dev) != 75 or len(patients) != 16 or patients & HOLDOUT):
        raise ValueError("数据分组与固定四人留出方案不符")
    return dev


def validate(dev, slides, numbers, maximum=SIZES[-1]):
    if (slides.shape != (12, maximum + VALID) or numbers.shape != slides.shape
            or np.any(slides >= len(dev))):
        raise ValueError("采样清单大小或切片编号不符")
    keys = (slides.astype(np.uint64) << 32) | numbers.astype(np.uint64)
    if np.unique(keys).size != keys.size:
        raise ValueError("存在重复图块")
    for j, r in enumerate(dev):
        flat = tiles.read_labels(r).T.ravel()
        idx = np.where(slides == j)
        ids = numbers[idx]
        if np.any(ids < 1) or np.any(ids > flat.size) or not np.array_equal(flat[ids-1], idx[0]):
            raise ValueError("编号、标签或五点质控不一致 " + r["block"])


def draw(dev, maximum):
    # 与原脚本相同，所有开发切片按类别汇总后一次随机洗牌。验证和训练取不相交的区段。
    rng = random.Random(SEED)
    slides = np.empty((12, maximum+VALID), dtype=np.uint16)
    numbers = np.empty_like(slides, dtype=np.uint32)
    flat = [tiles.read_labels(r).T.ravel() for r in dev]
    for k in range(12):
        positions = [np.flatnonzero(f == k) + 1 for f in flat]
        sizes = np.array([len(p) for p in positions])
        pool = list(range(int(sizes.sum())))
        if len(pool) < VALID + maximum:
            raise ValueError(f"类别 {k} 图块不足")
        rng.shuffle(pool)
        # 前 1,000 块留给内部验证，随后各档取相同训练序列的前缀。
        # 存储顺序为训练在前、验证在后，以便各模型使用同一份内存视图。
        chosen = np.asarray(pool[VALID:VALID+maximum] + pool[:VALID])
        del pool
        slides[k] = np.searchsorted(sizes.cumsum(), chosen, side="right")
        numbers[k] = np.concatenate(positions)[chosen]
    validate(dev, slides, numbers, maximum)
    return slides, numbers


def build():
    """Re-draw the frozen split without overwriting the submitted rank order."""
    dev, old_s, old_n = load()
    slides, numbers = draw(dev, SIZES[-1])
    if not np.array_equal(slides,old_s) or not np.array_equal(numbers,old_n):
        raise ValueError("Re-drawn sample does not match the study indices")
    WORK.mkdir(parents=True,exist_ok=True)
    with np.load(FILE,allow_pickle=False) as z:
        payload = dict(z)
    payload.update(slides=slides,numbers=numbers)
    np.savez_compressed(WORK/"indices.npz", **payload)
    print("Reproduced the stored sampling order:", WORK/"indices.npz")


def experiment_source(folder=BASE):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if plan["submission_manifest_sha256"] != sha(SAMPLES_FILE):
        raise ValueError("Submission manifest changed")
    return SAMPLES_FILE


def load(folder=None):
    folder = BASE if folder is None else folder
    file = folder / "indices.npz"
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    if sha(file) != plan["indices_sha256"]:
        raise ValueError("采样记录与源清单不符")
    dev = development(experiment_source(folder))
    with np.load(file, allow_pickle=False) as f:
        slides, numbers = f["slides"], f["numbers"]
        if f["image_ids"].tolist() != [int(r["image_id"]) for r in dev]:
            raise ValueError("切片顺序错误")
    validate(dev, slides, numbers)
    return dev, slides, numbers


if __name__ == "__main__":
    build()
