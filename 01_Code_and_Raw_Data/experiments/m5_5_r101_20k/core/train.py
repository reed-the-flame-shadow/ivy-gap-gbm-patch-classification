"""依次运行两种原版 ResNet 的三档训练。中断后用同一命令继续。"""
import csv
import gc
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision import models

if __package__:
    from . import sampling, train_inputs
    from .paths import DATA_DIR
else:
    import sampling, train_inputs
    from paths import DATA_DIR

OUT = DATA_DIR / "training_random"
WEIGHTS = DATA_DIR / "weights"
SEED = 42
CONFIG = {
    101: (5, 40, 0.5, "resnet101-63fe2227.pth",
          "63fe2227b86e8f1f2063f43a75c84d195911b6a0eace650907dd3dc62dd49a0a"),
    18: (2, 20, 0.8, "resnet18-f37072fd.pth",
         "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
}
QUEUE = [(arch, n) for arch in CONFIG for n in sampling.SIZES]
LAST = OUT / "resume.pt"


def key(arch, n):
    return f"resnet{arch}_{n}"


def save(path, obj):
    tmp = path.with_suffix(".tmp" + path.suffix)
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    elif path.suffix == ".csv":
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=obj[0].keys())
            writer.writeheader()
            writer.writerows(obj)
    else:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    # Windows 上看板或其他读取者可能短时占用目标文件。保留原子替换和断点完整性。
    deadline = time.monotonic() + (3 if path.name == "status.json" else 30)
    delay = 0.05
    while True:
        try:
            tmp.replace(path)
            break
        except PermissionError:
            if os.name != "nt" or time.monotonic() >= deadline:
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.5)


def status(state, **values):
    msg = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
               pid=os.getpid(), state=state, **values)
    try:
        save(OUT / "status.json", msg)
    except PermissionError:
        # 状态快照下次可刷新，训练日志仍输出。权重和轮次记录的失败必须上报。
        if os.name != "nt" or state in ("complete", "stopped"):
            raise
        print("Status file busy, skipping this dashboard update.", flush=True)
    print(json.dumps(msg, ensure_ascii=False), flush=True)


def parameters(arch, n, index_file=sampling.FILE):
    frozen, full, gamma, name, digest = CONFIG[arch]
    return dict(arch=arch, per_class=n, n_train=12*n, n_valid=12*sampling.VALID,
                sampling="class-wise random, separate tiles on shared development slides",
                seed=SEED, indices_sha256=sampling.sha(index_file), weights=name,
                weights_sha256=digest, frozen=frozen, full=full, gamma=gamma, step_size=10,
                optimizer="Adam", lr=0.01, batch_size=64, shuffle_train_and_valid=True,
                loss="CrossEntropyLoss", size=32, flip_horizontal=0.5, flip_vertical=0.5,
                mean=train_inputs.MEAN, std=train_inputs.STD, precision="float32",
                phases="frozen backbone (BN train), restore best frozen weights, unfreeze all; carry Adam and StepLR",
                selection="highest internal validation accuracy within fine-tuning, first in a tie",
                torch=str(torch.__version__), torchvision=str(torchvision.__version__))


def network(arch, device):
    model = {101: models.resnet101, 18: models.resnet18}[arch](weights=None)
    model.load_state_dict(torch.load(WEIGHTS / CONFIG[arch][3], map_location="cpu", weights_only=True))
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, 12)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=10, gamma=CONFIG[arch][2])
    return model, opt, scheduler


def epoch_pass(loader, train, model, opt, loss_fn, device, run, epoch, total):
    model.train(train)
    loss_sum = 0.0
    correct = 0
    begin = last = time.monotonic()
    with torch.set_grad_enabled(train):
        for step, (x, y) in enumerate(loader, 1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            if train:
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += int((out.argmax(1) == y).sum().item())
            if not math.isfinite(loss_sum):
                raise FloatingPointError(f"{run} epoch {epoch} non-finite loss")
            now = time.monotonic()
            if now-last >= 45 or (train and step == 25 and epoch == 1):
                status("train" if train else "valid", run=run, epoch=epoch, epochs=total,
                       batch=step, batches=len(loader), elapsed_s=round(now-begin,2))
                last = now
    count = len(loader.dataset)
    return loss_sum / count, correct / count


def read_ckpt(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def train_one(arch, n, bank, device, *, index_file=sampling.FILE, strategy=None):
    run = strategy or key(arch, n)
    folder = OUT / run
    folder.mkdir(exist_ok=True)
    cfg = parameters(arch, n, index_file)
    if strategy is not None:
        if arch != 101 or n != 20000 or strategy not in ("head_only", "full_from_start"):
            raise ValueError("Unexpected comparison arm")
        head = strategy == "head_only"
        cfg.update(strategy=strategy, frozen=45 if head else 0, full=0 if head else 45,
                   phases="FC only, BN running statistics update" if head else "All parameters from epoch 1",
                   selection="highest internal validation accuracy over 45 epochs, first in a tie",
                   stain_normalization=False)
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text("utf-8")) != cfg:
        raise ValueError("已有目录参数不兼容 " + run)
    save(config_path, cfg)
    torch.manual_seed(SEED)
    loaders = [train_inputs.loader(bank,n,flag) for flag in (True,False)]
    model, opt, sched = network(arch, device)
    if strategy is not None:
        if not head:
            model.requires_grad_(True)
        active = [k for k, w in model.named_parameters() if w.requires_grad]
        if (head and active != ["fc.weight","fc.bias"]) or (not head and len(active) != len(list(model.parameters()))):
            raise RuntimeError("Incorrect trainable parameters")
        save(folder/"trainable.json", dict(parameters=active, count=sum(w.numel() for w in model.parameters() if w.requires_grad),
                                           bn_running_stats_during_training=True))
    loss_fn = nn.CrossEntropyLoss()
    best_path = folder / "best.pt"
    frozen = cfg["frozen"]
    total = frozen + cfg["full"]
    records = []
    best = -1.0
    # 每次最优时和每五轮均有可恢复的状态。阶段交界只重载网络，延续旧脚本的优化器。
    previous = None
    for path in (best_path, LAST):
        if not path.exists():
            continue
        ck = read_ckpt(path)
        if ck["run"] == run and ck["config"] == cfg:
            if previous is None or ck["epoch"] > previous["epoch"]:
                previous = ck
        del ck
    if previous is not None:
        model.load_state_dict(previous["state_dict"])
        opt.load_state_dict(previous["optimizer"])
        sched.load_state_dict(previous["scheduler"])
        records = previous["history"]
        best = previous["best_acc"]
        torch.set_rng_state(previous["rng"])
        torch.cuda.set_rng_state(previous["cuda_rng"])
        if len(records) > frozen:
            model.requires_grad_(True)
        del previous
        save(folder / "history.csv", records)
    for ep in range(len(records)+1, total+1):
        if strategy is None and ep == frozen + 1:
            model.requires_grad_(True)
            model.load_state_dict(read_ckpt(best_path)["state_dict"])
            best = -1.0
        phase = "frozen" if ep <= frozen else "full"
        lr = opt.param_groups[0]["lr"]
        start = time.monotonic()
        status("start_epoch", run=run, phase=phase, epoch=ep, epochs=total, lr=lr)
        tr, ta = epoch_pass(loaders[0], True, model, opt, loss_fn, device, run, ep, total)
        vl, va = epoch_pass(loaders[1], False, model, opt, loss_fn, device, run, ep, total)
        rec = dict(epoch=ep, phase=phase, lr=lr, train_loss=tr, train_accuracy=ta,
                   valid_loss=vl, valid_accuracy=va, seconds=round(time.monotonic()-start,3))
        records.append(rec)
        improved = va > best
        best = max(va, best)
        sched.step()
        if improved or ep % 5 == 0 or ep in (frozen, total):
            snap = dict(run=run, config=cfg, epoch=ep, history=records, best_acc=best,
                        state_dict=model.state_dict(), optimizer=opt.state_dict(),
                        scheduler=sched.state_dict(), rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state())
            save(best_path if improved else LAST, snap)
            del snap
        save(folder / "history.csv", records)
        status("epoch_done", run=run, epochs=total, **rec)
    winner = max(records if strategy else records[frozen:],key=lambda x:x["valid_accuracy"])
    ck = read_ckpt(best_path)
    if ck["epoch"] != winner["epoch"] or ck["best_acc"] != winner["valid_accuracy"]:
        raise RuntimeError("最佳轮次核对失败 " + run)
    model.load_state_dict(ck["state_dict"])
    del ck
    _, checked = epoch_pass(loaders[1], False, model, opt, loss_fn, device, run, total, total)
    result = dict(run=run, n_train=12*n, n_valid=12*sampling.VALID,
                  best_epoch=winner["epoch"], best_valid_accuracy=winner["valid_accuracy"],
                  reloaded_valid_accuracy=checked,
                  last_train_accuracy=records[-1]["train_accuracy"],
                  last_valid_accuracy=records[-1]["valid_accuracy"],
                  seconds=sum(r["seconds"] for r in records),
                  checkpoint=f"{run}/best.pt", indices_sha256=cfg["indices_sha256"])
    save(folder / "complete.json", result)
    return result

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    torch.set_num_threads(1)
    for _, _, _, name, digest in CONFIG.values():
        if sampling.sha(WEIGHTS / name) != digest:
            raise ValueError("预训练权重不符 " + name)
    tasks, results = [], []
    for arch, n in QUEUE:
        folder = OUT / key(arch, n)
        if (folder / "complete.json").exists():
            if (not (folder / "best.pt").exists()
                    or json.loads((folder / "config.json").read_text("utf-8")) != parameters(arch,n)):
                raise ValueError("已完成模型与当前设定不符 " + folder.name)
            results.append(json.loads((folder / "complete.json").read_text("utf-8")))
        else:
            tasks.append((arch,n))
    save(OUT / "queue.json", [parameters(a,n) for a,n in QUEUE])
    status("started", gpu=torch.cuda.get_device_name(0), queue=[key(a,n) for a,n in tasks])
    if tasks:
        bank = train_inputs.load_inputs(lambda msg: status("inputs", message=msg))
        device = torch.device("cuda:0")
        for arch, n in tasks:
            result = train_one(arch,n,bank,device)
            results.append(result)
            save(OUT / "results.csv", results)
            status("run_done", **result)
            gc.collect()
            torch.cuda.empty_cache()
    save(OUT / "results.csv", results)
    status("complete", runs=len(results))


if __name__ == "__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    # Windows 与其他平台均使用进程级互斥，避免重复启动写入同一批输出。
    with (OUT / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException as e:
            status("stopped", error=repr(e))
            raise
