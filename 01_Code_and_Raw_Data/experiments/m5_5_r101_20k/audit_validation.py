"""Replay internal validation in class/rank order. Diagnostic only, no gradient or selection."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from run import train, train_inputs, torch, np, csv, json, read, rows, selection, check, tiles, FROZEN, ARMS, paths, archive
OUT = paths.WORK / "S12" / "training"
import cv2
from torchvision.models import resnet101
import torch.nn.functional as F


@torch.inference_mode()
def replay(arm, ck, bank, dev, slides, numbers):
    epoch=ck['epoch']
    cfg=ck['config']
    check(cfg['indices_sha256']==read(FROZEN/'config.json')['indices_sha256'] and cfg['batch_size']==64,'Configuration')
    model=resnet101(weights=None,num_classes=12)
    model.load_state_dict(ck['state_dict'])
    model.eval().cuda()
    logits=torch.cat([model(x.cuda()).cpu() for x in bank.split(64)])
    labels=torch.arange(12).repeat_interleave(1000)
    lost=F.cross_entropy(logits,labels,reduction='none').double().numpy()
    truth=labels.numpy()
    pred=logits.argmax(1).numpy()
    accuracy=float(np.mean(truth==pred))
    recorded=ck['history'][-1]
    check(np.isfinite(lost).all() and recorded['epoch']==epoch and accuracy==recorded['valid_accuracy'], 'Accuracy mismatch')
    check(np.isclose(lost.mean(),recorded['valid_loss'],rtol=.0001),'Loss mismatch')
    i=lost.argmax()
    j=int(slides.ravel()[i])
    data=dict(strategy=arm,epoch=epoch,tiles=len(lost),correct=int((truth==pred).sum()),accuracy=accuracy,
              mean_loss=lost.mean(),median_loss=np.median(lost),p99_loss=np.percentile(lost,99),
              max_loss=lost[i],loss_above_10=int(np.sum(lost>10)),loss_above_100=int(np.sum(lost>100)),
              worst_share=float(lost[i]/lost.sum()),worst_source=dev[j]['block'],
              worst_tile_id=dev[j]['image_id']+'_'+str(numbers.ravel()[i]),
              reference=tiles.NAMES[int(truth[i])],predicted=tiles.NAMES[int(pred[i])])
    print(data,flush=True)
    return data


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    models=archive.control_paths()
    OUT.mkdir(parents=True,exist_ok=True)
    dev,s,n=selection()
    s,n=s[:,20000:],n[:,20000:]
    check(s.shape==(12,1000),'Validation index')
    bank=train_inputs.load_inputs(lambda _:None,selection=(dev,s,n)).reshape(12000,3,32,32)
    results=[]
    for arm in ('two_stage',*ARMS):
        epoch,path=models[arm]
        ck=train.read_ckpt(path)
        check(ck['epoch']==epoch and ck['run']==('resnet101_20000' if arm=='two_stage' else arm),'Wrong archived endpoint')
        results.append(replay(arm,ck,bank,dev,s,n))
        del ck
    train.save(OUT/'validation_audit.csv',results)
    return results


if __name__=='__main__':
    main()
