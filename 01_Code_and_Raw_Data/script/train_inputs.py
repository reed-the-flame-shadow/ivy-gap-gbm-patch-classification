"""每张 H&E 只解码一次，入选图块按旧 JPEG、PIL 及 Resize(32) 路径读取。"""
import io
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms as T

if __package__:
    from . import sampling, tiles
else:
    import sampling, tiles

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_inputs(progress=print, *, selection=None):
    """只在内存中缓存共用的训练/验证输入。归一化逐像素，和水平、垂直翻转可交换。"""
    if selection is None:
        if sampling.experiment_source() != sampling.SAMPLES_FILE:
            raise ValueError("当前样本已变更，请先按当前清单重新抽样，不能使用历史抽样训练。")
        selection = sampling.load()
    dev, slides, numbers = selection
    resize = T.Resize(32)
    bank = torch.empty((*slides.shape, 3, 32, 32), dtype=torch.float32)
    norm = T.Normalize(MEAN, STD, inplace=True)
    start = time.monotonic()
    for j, row in enumerate(dev):
        cls, col = np.where(slides == j)
        ids = numbers[cls, col]
        if not len(ids):
            continue
        batch = np.empty((len(ids),32,32,3), dtype=np.uint8)
        stream = tiles.iter_jpegs(row, ids)
        for i, ((name, label, data), k) in enumerate(zip(stream, cls, strict=True)):
            if label != k or name != f"{row['block']}_HE_{ids[i]:04d}.jpg":
                raise ValueError("抽样位置与切片不符 " + name)
            with Image.open(io.BytesIO(data)) as patch:
                batch[i] = np.asarray(resize(patch))
        rgb = torch.from_numpy(batch).permute(0,3,1,2).contiguous().float().div_(255)
        bank[cls,col] = norm(rgb)
        progress(f"input {j+1}/{len(dev)} {row['block']} n={len(ids)} {time.monotonic()-start:.1f}s")
    return bank


def batch_from(bank, ids, start, size, train):
    rows = torch.as_tensor(ids, dtype=torch.long)
    labels = rows // size
    images = bank[labels, start + rows % size]
    # 每个图块各抽两次，顺序为水平、垂直，每次独立概率 0.5。
    if train:
        flips = torch.rand(len(ids), 2) < 0.5
        for axis, mask in zip((-1,-2), flips.T):
            images[mask] = images[mask].flip(axis)
    return images, labels


def loader(bank, per_class, train):
    available = bank.shape[1] - sampling.VALID
    if not 0 < per_class <= available:
        raise ValueError("训练档位超出已加载的图块范围")
    start, n = (0, per_class) if train else (available, sampling.VALID)
    return DataLoader(range(12*n), batch_size=64, shuffle=True,
                      collate_fn=lambda ids: batch_from(bank, ids, start, n, train))
