"""Verify each source CSV and aggregate 12-class counts without loading the full cohort."""
import csv, hashlib, io, json, sys
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.csv as ac
import pyarrow.compute as pc

SUB = ['Classical','Mesenchymal','Neural','Proneural']
LAB = ['PNZ','HBV','IT','LE','MVP','NE','BG','PAN_PNN'] + ['CT_'+x for x in SUB]
STAGES = ['raw','pool']
SIZES = ['5k','10k','20k']
FLAGS = ['train','validation','unsampled','holdout','excluded']
SCOPES = ['all','train','validation','unsampled','common_unsampled']
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as h:
        return list(csv.DictReader(h))
def sha(block):
    return hashlib.sha256(block).hexdigest()
def load(src):
    meta=rows(src/'metadata.csv')
    models=rows(src/'models.csv')
    pal={r['mask_code']:r['mask_region'] for r in rows(src/'mask_palette.csv')}
    assert len(meta)==len(set(s['image_id'] for s in meta))==len(set(s['file'] for s in meta))==93
    assert {r['prefix'] for r in models}=={a+'_'+s for a in ['R18','R101'] for s in SIZES}
    assert len(set(r['indices_sha256'] for r in models))==1 and len(models)==6
    for r in models: assert int(r['per_class'])==1000*int(r['prefix'].split('_')[-1][:-1])
    for p in {r['patient'] for r in meta}:
        assert len({(s['ct_subtype'],s['group']) for s in meta if s['patient']==p})==1
    return meta,models,pal
def encode(d,key,labels):
    a=pc.index_in(d[key],value_set=pa.array(labels,type=pa.string()))
    assert a.null_count==0,(key,pc.unique(d[key]).to_pylist())
    return a.to_numpy()
def edge_mask(yy,valid,w,h):
    # Mark both tiles at viable CT/non-CT transitions sharing a horizontal or vertical edge.
    z=(yy>=8).reshape(w,h)
    v=valid.reshape(w,h)
    edge=np.zeros_like(v)
    for a,b in [(np.s_[:-1,:],np.s_[1:,:]),(np.s_[:,:-1],np.s_[:,1:])]:
        hit=(z[a]!=z[b])&v[a]&v[b]
        edge[a]|=hit
        edge[b]|=hit
    return edge.ravel()
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from script.paths import RESULTS, WORK

def run(src,cache):
    if not __debug__: raise ValueError("Assertions must remain enabled")
    meta,models,pal=load(src)
    counts=np.zeros((93,6,2,len(SCOPES),12,12),dtype=np.int64)
    changes=np.zeros((93,6,6),dtype=np.int64)
    edge=np.zeros((93,6,2,2,2,2),dtype=np.int64)
    markers=[]
    group_totals={}
    sampled=np.zeros((3,2,12),dtype=np.int64)
    for i,s in enumerate(meta):
        block=(src/s['file']).read_bytes()
        assert sha(block)==s['sha256'],s['file']
        headers=block.split(b'\n',1)[0].decode('utf-8-sig').strip().split(',')
        types={k:(pa.int32() if j<7 else pa.string()) for j,k in enumerate(headers)}
        d=ac.read_csv(io.BytesIO(block),read_options=ac.ReadOptions(block_size=2**22),convert_options=ac.ConvertOptions(column_types=types,strings_can_be_null=False))
        hold=s['group']=='Holdout'
        assert s['group'] in ('Holdout','Development')
        w,h=int(s['grid_width']),int(s['grid_height'])
        assert w*h==d.num_rows==int(s['tiles']) and w==int(s['width'])//45 and h==int(s['height'])//45
        ix=d['tile_number'].to_numpy()-1
        assert np.array_equal(np.sort(ix),np.arange(w*h))
        x,y=ix//h,ix%h
        for k,v in zip(headers[1:7],(x,y,x*45,y*45,x*45+22,y*45+22)):
            assert np.array_equal(d[k].to_numpy(),v)
        qc=encode(d,'qc_status',['eligible','five_point_excluded','unmatched'])
        ok=qc==0
        assert np.bincount(qc,minlength=3).tolist()==[int(s[k]) for k in ('eligible','five_point_excluded','unmatched')]
        group_totals.setdefault(s['group'],np.zeros(3,dtype=int))[:] += np.bincount(qc,minlength=3)
        masks=encode(d,'mask_code',list(pal))
        lookup=np.array([LAB.index('CT_'+s['ct_subtype'] if z=='CT' else z) if z!='Unmatched' else -1 for z in pal.values()])
        assert np.array_equal(lookup[masks]==-1,qc==2)
        ref=encode(d,'reference_12',LAB+['','Unmatched'])
        assert np.array_equal(ref[ok],lookup[masks[ok]])
        order=np.argsort(ix)
        border=edge_mask(ref[order],ok[order],w,h)[ix]
        roles=[]
        for n,sz in enumerate(SIZES):
            r=encode(d,'role_'+sz,FLAGS)
            assert np.array_equal(r==4,~ok) and (np.all(r[ok]==3) if hold else np.all(r[ok]<3))
            assert (r==0).sum()==int(s['train_'+sz]) and (r==1).sum()==int(s['validation'])
            if n: assert np.array_equal(roles[0]==1,r==1) and np.all(r[roles[-1]==0]==0)
            for j in [0,1]:sampled[n,j]+=np.bincount(ref[r==j],minlength=12)
            roles.append(r)
        for j,model in enumerate(models):
            r=roles[SIZES.index(model['prefix'].split('_')[1])]
            masks2=[ok,r==0,r==1,r==2,roles[-1]==2]
            preds=[]
            for k,stage in enumerate(STAGES):
                name=model['prefix']+'_'+stage
                p=encode(d,name,LAB+[''])
                flag=encode(d,name+'_ok',['0','1',''])
                assert np.array_equal(p==12,~ok) and np.array_equal(flag==2,~ok)
                assert np.array_equal(flag[ok],p[ok]==ref[ok]),(i,name)
                pair=ref*12+p
                for l,m in enumerate(masks2[:1] if hold else masks2):
                    counts[i,j,k,l]=np.bincount(pair[m],minlength=144).reshape(12,12)
                assert counts[i,j,k,0].trace()==(flag==1).sum()
                if not hold: assert np.array_equal(counts[i,j,k,0],counts[i,j,k,1:4].sum(0))
                ct=(ref>=8)*2+(p>=8)
                for e,m in enumerate([ok&~border,border]):
                    edge[i,j,k,e]=np.bincount(ct[m],minlength=4).reshape(2,2)
                    err=np.flatnonzero(m&((ref>=8)!=(p>=8)))
                    if len(err):
                        t=err[ix[err].argmin()]
                        markers.append([i,j,k,e,len(err),int(ix[t]+1),int(x[t]),int(y[t]),LAB[ref[t]],LAB[p[t]]])
                preds.append(p)
            raw,pool=preds
            correct=(raw==ref)&ok
            after=(pool==ref)&ok
            changes[i,j]=[ok.sum(),correct.sum(),after.sum(),(correct&~after).sum(),(after&~correct).sum(),(raw!=pool).sum()]
        if i%10==0 or i==92: print('Verified',i+1,'of',len(meta),flush=True)
    assert group_totals['Development'][0]==9368698 and group_totals['Holdout'][0]==2289503
    assert sum(group_totals.values()).tolist()==[11658201,817064,2]
    assert np.all(sampled[:,1]==1000) and np.all(sampled[:,0]==np.array([5000,10000,20000])[:,None])
    ex=next(i for i,r in enumerate(meta) if r['image_id']=='292324314')
    mj=next(j for j,m in enumerate(models) if m['prefix']=='R101_20k')
    assert counts[ex,mj,1,0].sum()==126450
    if src.resolve()==RESULTS.resolve(): assert counts[ex,mj,1,0].trace()==104595
    signature=sha(b''.join((src/k).read_bytes() for k in ['metadata.csv','models.csv','mask_palette.csv']))
    np.savez_compressed(cache,counts=counts,changes=changes,edge=edge,markers=np.asarray(markers),signature=signature)
    print('Reference tiles by QC status',group_totals)
if __name__=='__main__':
    pa.set_cpu_count(4)
    if len(sys.argv) not in (1,3): raise SystemExit("extract.py [input_dir counts.npz]")
    source,output = map(Path,sys.argv[1:]) if len(sys.argv)==3 else (RESULTS,WORK/"counts.npz")
    output.parent.mkdir(parents=True,exist_ok=True)
    run(source,output)
