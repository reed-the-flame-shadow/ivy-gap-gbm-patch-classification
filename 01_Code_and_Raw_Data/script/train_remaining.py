"""基于统一的开发组抽样索引训练六组模型，重启时跳过已经完成的组。"""
import gc
import json
import os

import torch

if __package__:
    from . import cohort as v, sampling, train, train_inputs
else:
    import cohort as v, sampling, train, train_inputs


def main():
    train.OUT, train.LAST = v.OUT, v.OUT / "resume_remaining.pt"
    v.OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    if sampling.SIZES != (5000, 10000, 20000) or train.SEED != 42:
        raise ValueError("抽样档位或种子不符")
    for _, _, _, name, digest in train.CONFIG.values():
        if sampling.sha(train.WEIGHTS / name) != digest:
            raise ValueError("预训练权重校验失败 " + name)
    selection = v.selection()
    configs, tasks, results = [], [], []
    for arch in (18, 101):
        for n in sampling.SIZES:
            folder = v.OUT / train.key(arch, n)
            cfg = train.parameters(arch, n, v.INDEX)
            configs.append(cfg)
            done = folder / "complete.json"
            if not done.exists():
                tasks.append((arch, n))
                continue
            result = json.loads(done.read_text("utf-8"))
            if (not (folder / "best.pt").is_file() or result["run"] != folder.name
                    or json.loads((folder / "config.json").read_text("utf-8")) != cfg
                    or result["indices_sha256"] != cfg["indices_sha256"]):
                raise ValueError("已完成组与当前配置不符 " + folder.name)
            results.append(result)
    train.save(v.OUT / "queue.json", configs)
    if tasks:
        first = train.key(*tasks[0])
        train.status("started", gpu=torch.cuda.get_device_name(0), run=first,
                     queue=[train.key(*t) for t in tasks])
        bank = train_inputs.load_inputs(
            lambda msg: train.status("inputs", run=first, message=msg), selection=selection)
        for arch, n in tasks:
            result = train.train_one(arch, n, bank, torch.device("cuda:0"), index_file=v.INDEX)
            results.append(result)
            train.save(v.OUT / "results.csv", results)
            train.status("run_done", **result)
            gc.collect()
            torch.cuda.empty_cache()
    train.save(v.OUT / "results.csv", results)
    train.status("complete", runs=len(results))


if __name__ == "__main__":
    train.OUT, train.LAST = v.OUT, v.OUT / "resume_remaining.pt"
    v.OUT.mkdir(parents=True,exist_ok=True)
    with (v.OUT / "queue.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            main()
        except BaseException as exc:
            train.status("stopped", error=repr(exc))
            raise
