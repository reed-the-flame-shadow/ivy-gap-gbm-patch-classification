"""固定四患者整片推理。旧版 45px JPEG -> PIL Resize(32)，12 类，六轮同步池化。"""
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from multiprocessing import shared_memory

import numpy as np
from PIL import Image

if __package__:
    from . import sampling, tiles
    from .paths import WORK
else:
    import sampling, tiles
    from paths import WORK

RUN = "resnet101_5000"
OUT = WORK / "holdout"
ORDER = ("W13", "W21", "W27", "W48")
BATCH = 64


def cohort():
    test = [r for r in tiles.samples() if r["split"].startswith("Holdout/")]
    if Counter(r["patient"] for r in test) != dict(zip(ORDER,(5,5,4,4))):
        raise ValueError("Changed holdout")
    return sorted(test,key=lambda r:(ORDER.index(r["patient"]),r["block"],int(r["section"])))


def prepare(row, name):
    # 只作内存裁剪，读取顺序与旧脚本的 x*height+y+1 编号一致。
    mem = shared_memory.SharedMemory(name=name)
    try:
        labels = tiles.read_labels(row)
        series = labels.T.ravel()
        ids = np.flatnonzero(series >= 0) + 1
        x = np.ndarray((len(ids),32,32,3),np.uint8,buffer=mem.buf)
        for j,((fn,c,buf),k) in enumerate(zip(tiles.iter_jpegs(row,ids),ids,strict=True)):
            if c != series[k-1] or fn != f"{row['block']}_HE_{k:04d}.jpg":
                raise ValueError(fn)
            with Image.open(io.BytesIO(buf)) as im:
                x[j] = np.asarray(im.resize((32,32),Image.Resampling.BILINEAR))
        return len(ids)
    finally:
        mem.close()


def smooth(grid):
    """按 06pool_result.py 的先 x 后 y 顺序处理并列。负值不投票、也不填补。"""
    cur = grid.copy()
    h,w = cur.shape
    for radius in [1,2]*3:
        size = 2*radius+1
        padded = np.pad(cur, radius, constant_values=-1)
        counts = np.zeros((12,h,w),np.uint8)
        first = np.full_like(counts, 25)
        yy,xx = np.indices((h,w))
        for dx in range(size):
            for dy in range(size):
                label = padded[dy:dy+h,dx:dx+w]
                ok = label>=0
                loc = (label[ok],yy[ok],xx[ok])
                counts[loc] += 1
                first[loc] = np.minimum(first[loc],dx*size+dy)
        switch = (cur>=0) & (counts[cur.clip(min=0),yy,xx] < size)
        score = 26*counts.astype(np.int16)-first
        score[counts==0] = -100
        score[6] = -1
        best = score.argmax(axis=0)
        cur[switch] = best[switch]
    return cur


def predict_blocks(model, cfg):
    import torch
    from torchvision import transforms
    norm = transforms.Normalize(cfg["mean"],cfg["std"],inplace=True)
    static = torch.zeros((BATCH,3,32,32),dtype=torch.float32,device="cuda")
    graph = None
    use_graph = True

    def predict(images):
        nonlocal graph, use_graph
        result = []
        for start in range(0,len(images),BATCH*32):
            buf = torch.from_numpy(images[start:start+BATCH*32])
            buf = norm(buf.permute(0,3,1,2).contiguous().float().div_(255)).cuda()
            chunks = []
            for batch in buf.split(BATCH):
                if len(batch) == BATCH and use_graph:
                    if graph is None:
                        static.copy_(batch)
                        for _ in range(3):
                            expected = model(static)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                            graph_out = model(static)
                        graph.replay()
                        if not torch.equal(graph_out,expected):
                            use_graph=False
                        print("CUDA graph logits identical:",use_graph,flush=True)
                        predict.out = graph_out
                    if use_graph:
                        static.copy_(batch)
                        graph.replay()
                        logits = predict.out
                    else:
                        logits = model(batch)
                else:
                    logits = model(batch)
                chunks.append(torch.where(logits.isfinite().all(dim=1),logits.argmax(1),-1))
            result.append(torch.cat(chunks).cpu().numpy())
        pred = np.concatenate(result).astype(np.int8)
        if (pred<0).any():
            raise FloatingPointError("non-finite logits")
        return pred
    return predict


def main():
    if __package__:
        from . import review_evaluate as rv, paths
    else:
        import review_evaluate as rv, paths
    rows=cohort()
    roles={r["image_id"]:"LOPO" for r in rows}
    rv.OUT=paths.WORK/"holdout"
    rv.evaluate([RUN], rows=rows,roles=roles)


if __name__=="__main__":
    main()
