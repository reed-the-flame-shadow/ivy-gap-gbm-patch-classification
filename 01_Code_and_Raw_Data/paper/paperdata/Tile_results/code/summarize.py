"""Calculate numeric tables from verified tile counts. Run extract.py first."""
from extract import *
from functools import lru_cache
from collections import defaultdict,Counter
from scipy.stats import t, beta
import math
data=defaultdict(list)
def emit(name,base,**other):
    data[name].append({**base,**other})
def ratio(x,y): return float(x)/float(y) if y else None
def avg(x):
    a=[f for f in x if f is not None]
    return float(np.mean(a)) if a else None
@lru_cache(None)
def critical(n): return float(t.ppf(0.975,n-1))
def ci(values):
    obs=[float(x) for x in values if x is not None]
    n=len(obs)
    mean=avg(obs)
    sd=float(np.std(obs,ddof=1)) if n>=2 else None
    spread=critical(n)*sd/math.sqrt(n) if n>=2 else None
    return dict(valid_n=n,mean=mean,sd=sd,lower95=mean-spread if n>=2 else None,upper95=mean+spread if n>=2 else None)
def numbers(tp,ref,pred):
    return dict(reference=ref,predicted=pred,tp=tp,fp=pred-tp,fn=ref-tp,
                precision=ratio(tp,pred),recall=ratio(tp,ref),f1=ratio(2*tp,ref+pred),iou=ratio(tp,ref+pred-tp))
def score(m):
    r=m.sum(1); p=m.sum(0)
    stats=[numbers(int(m[i,i]),int(r[i]),int(p[i])) for i in range(len(m))]
    overall=dict(tiles=int(m.sum()),correct=int(m.trace()),accuracy=ratio(m.trace(),m.sum()))
    for key in ('precision','recall','f1'):
        vals=[x[key] for x in stats]
        overall['macro_'+key]=avg(vals)
        overall['k_'+key]=sum(j is not None for j in vals)
    return overall,stats
def collapse(m,k):
    a=np.eye(k,dtype=np.int64)[np.minimum(np.arange(12),k-1)]
    return a.T@m@a
def detection(m):
    ref=int(m[8:].sum()); pred=int(m[:,8:].sum())
    detected=int(m[8:,8:].sum()); exact=int(m[8:,8:].trace())
    return dict(**numbers(detected,ref,pred),ct_wrong_subtype=detected-exact,ct_exact=exact,
                ct_miss_rate=ratio(ref-detected,ref),nonct_share_of_pred_ct=ratio(pred-detected,pred),
                ct_exact_rate=ratio(exact,ref),ct_conditional=ratio(exact,detected))
def matrix_rows(name,key,m,lab):
    for l,ar in zip(lab,m):
        emit(name,key,reference_class=l,**{c:int(x) for c,x in zip(lab,ar)},row_total=int(ar.sum()))
def calls(m):
    z=m[:,8:].sum(0); order=np.sort(z); mx=int(order[-1])
    win=int(np.argmax(z)) if mx and order[-1]!=order[-2] else None
    label=SUB[win] if win is not None else ('Tie' if mx else 'No_CT')
    outside=int(m[:8,win+8].sum()) if win is not None else None
    return dict(**{'votes_'+s:int(n) for s,n in zip(SUB,z)},ct_votes=int(z.sum()),call=label,
                margin=mx-int(order[-2]),winner_nonct=outside,winner_nonct_fraction=ratio(outside,mx) if win is not None else None)
def ci_set(name,base,rows0,metrics):
    for k in metrics: emit(name,base,metric=k,**ci([r[k] for r in rows0]))
def compare(left,right):
    diffs=[100*(b-a) for a,b in zip(left,right) if a is not None and b is not None]
    return {k if k=='valid_n' else k+'_pp':u for k,u in ci(diffs).items()}
def write(out):
    out.mkdir(exist_ok=True,parents=True)
    for name,rec in sorted(data.items()):
        fields=list(rec[0])
        assert all(list(r)==fields for r in rec),name
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as h:
            writer=csv.DictWriter(h,fieldnames=fields)
            writer.writeheader();writer.writerows(rec)
        print(name,len(rec))
def run(src,cache,out):
    if not __debug__: raise ValueError("Assertions must remain enabled")
    meta,models,pal=load(src)
    with np.load(cache,allow_pickle=False) as f:
        assert str(f['signature'])==sha(b''.join((src/k).read_bytes() for k in ['metadata.csv','models.csv','mask_palette.csv']))
        counts,changes,edges,markers=[f[k] for k in ['counts','changes','edge','markers']]
    assert counts.shape==(93,6,2,5,12,12)
    groups=['Holdout','Development']
    idx={g:[i for i,x in enumerate(meta) if x['group']==g] for g in groups}
    pats={g:sorted({meta[i]['patient'] for i in idx[g]},key=lambda p:int(p[1:])) for g in groups}
    assert [len(pats[g]) for g in groups]==[4,16] and [len(idx[g]) for g in groups]==[18,75]
    pat_idx={p:[i for i,x in enumerate(meta) if x['patient']==p] for g in groups for p in pats[g]}
    types={p:meta[ii[0]]['ct_subtype'] for p,ii in pat_idx.items()}
    def section(i):
        s=meta[i]
        return {k:s[k] for k in ['group','patient','ct_subtype','image_id','sub_block','section']}
    for i,s in enumerate(meta):
        emit('S11_section_QC',section(i),**{k:int(s[k]) for k in ['tiles','five_point_excluded','unmatched','eligible','validation','train_5k','train_10k','train_20k']},file=s['file'],sha256=s['sha256'])
    for g in groups:
        for l,lab in enumerate(LAB):
            amounts=[int(counts[pat_idx[p],0,0,0,l,:].sum()) for p in pats[g]]
            emit('S05_coverage',dict(group=g,label=lab),patients=len(pats[g]),patients_with_reference=sum(v>0 for v in amounts),
                 sections_with_reference=int((counts[idx[g],0,0,0,l,:].sum(1)>0).sum()),reference=sum(amounts))
    metrics=['accuracy','macro_precision','macro_recall','macro_f1']
    ctmetrics=['precision','recall','f1','iou','ct_miss_rate','nonct_share_of_pred_ct','ct_exact_rate','ct_conditional']
    classmetrics=['precision','recall','f1','iou']
    nine=LAB[:8]+['CT']
    bypat={}
    for g in groups:
        ids=idx[g]
        for j,model in enumerate(models):
            mod=model['prefix']
            for k,stage in enumerate(STAGES):
                key=dict(group=g,model=mod,stage=stage)
                c=counts[:,j,k]
                mat=c[ids,0].sum(0)
                overall,byclass=score(mat)
                all9,by9=score(collapse(mat,9))
                info={**key,'patients':len(pats[g]),'sections':len(ids)}
                emit('S05_overall_12',info,**overall)
                emit('S05_histology_9',info,**all9)
                matrix_rows('S08_group_12_counts',key,mat,LAB)
                matrix_rows('S08_group_9_counts',key,collapse(mat,9),nine)
                for l,lab in enumerate(LAB):
                    emit('S08_group_12_row_fractions',key,reference_class=lab,**{x:ratio(v,mat[l].sum()) for x,v in zip(LAB,mat[l])},reference=int(mat[l].sum()))
                emit('S09_CT_detection',key,**detection(mat))
                for l,lab in enumerate(SUB):
                    ar=mat[l+8]; pp=mat[:,l+8]
                    emit('S09_CT_errors_by_subtype',key,subtype=lab,reference=int(ar.sum()),matched=int(ar[l+8]),
                        different_ct=int(ar[8:].sum()-ar[l+8]),missed_ct=int(ar[:8].sum()),miss_rate=ratio(ar[:8].sum(),ar.sum()),
                        predicted=int(pp.sum()),from_nonct=int(pp[:8].sum()),nonct_fraction=ratio(pp[:8].sum(),pp.sum()))
                for l,lab in enumerate(nine): emit('S07_histology_9_class',key,label=lab,**by9[l])
                for scope in ([0] if g=='Holdout' else [0,1,2,3,4]):
                    m=c[ids,scope].sum(0)
                    sz=mod.split('_')[-1]
                    if scope==1: assert m.sum()==int(model['per_class'])*12 and np.all(m.sum(1)==int(model['per_class']))
                    if scope==2: assert m.sum()==12000 and np.all(m.sum(1)==1000)
                    nonempty=[i for i in ids if c[i,scope].sum()]
                    a,b=score(m)
                    sk={**key,'scope':SCOPES[scope]}
                    emit('S05_role_summary',sk,patients=len({meta[i]['patient'] for i in nonempty}),sections=len(nonempty),**a)
                    if scope:
                        matrix_rows('S08_development_roles_12',sk,m,LAB)
                        for l,lab in enumerate(LAB): emit('S07_development_roles_class',sk,label=lab,**b[l])
                per=[];hist=[];det=[];rows12=defaultdict(list);rows9=defaultdict(list)
                cm=np.zeros((4,6),dtype=np.int64)
                for p in pats[g]:
                    ids0=pat_idx[p]
                    m=c[ids0,0].sum(0)
                    a,b=score(m); d=detection(m); a9,b9=score(collapse(m,9))
                    per.append(a);hist.append(a9);det.append(d)
                    bypat[g,mod,stage,p]={**a,**{'ct_'+k:d[k] for k in ['precision','recall','f1','iou']},'ct_exact_rate':d['ct_exact_rate'],'accuracy9':a9['accuracy']}
                    pk={**key,'patient':p,'ct_subtype':types[p]}
                    emit('S06_patient_12',pk,sections=len(ids0),**a)
                    emit('S06_patient_9',pk,sections=len(ids0),**a9)
                    emit('S09_CT_patient',pk,**d)
                    matrix_rows('S08_patient_12_counts',pk,m,LAB)
                    vote=calls(m)
                    call=vote['call']
                    emit('S09_case_votes',pk,**vote,match=int(call==types[p]))
                    cm[SUB.index(types[p]),(SUB+['Tie','No_CT']).index(call)]+=1
                    for l,lab in enumerate(LAB):
                        z=b[l]
                        rows12[l].append(z)
                        status=('detected' if z['tp'] else 'no_overlap') if z['reference'] and z['predicted'] else ('missed' if z['reference'] else 'only_predicted' if z['predicted'] else 'absent_both')
                        emit('S07_patient_class',pk,label=lab,**z,status=status)
                    for l,lab in enumerate(nine):
                        rows9[l].append(b9[l])
                        emit('S07_patient_histology',pk,label=lab,**b9[l])
                    if g=='Development':
                        for scope in [1,2,3,4]:
                            mm=c[ids0,scope].sum(0)
                            emit('S06_patient_roles',pk,scope=SCOPES[scope],**score(mm)[0])
                n=len(per); hit=int(cm[:,:4].trace())
                emit('S09_case_agreement',key,patients=n,matching=hit,discordant=n-hit-int(cm[:,4:].sum()),ties=int(cm[:,4].sum()),no_ct=int(cm[:,5].sum()),agreement=ratio(hit,n),
                     exact_lower95=float(beta.ppf(.025,hit,n-hit+1)) if hit else 0.,exact_upper95=float(beta.ppf(.975,hit+1,n-hit)) if hit<n else 1.)
                for lab,ar in zip(SUB,cm): emit('S09_case_matrix',key,reference_class=lab,**{k:int(x) for k,x in zip(SUB+['Tie','No_CT'],ar)},patients=int(ar.sum()))
                ci_set('S06_patient_CI_12',key,per,metrics)
                ci_set('S06_patient_CI_9',key,hist,metrics)
                ci_set('S09_CT_patient_CI',key,det,ctmetrics)
                for l,lab in enumerate(LAB):
                    vals=rows12[l]
                    emit('S07_group_class',key,label=lab,**byclass[l],patients_ref=sum(x['reference']>0 for x in vals),
                         patients_pred=sum(x['predicted']>0 for x in vals),patients_missed=sum(x['reference']>0 and x['predicted']==0 for x in vals),
                         patients_no_overlap=sum(x['reference']>0 and x['predicted']>0 and x['tp']==0 for x in vals))
                    ci_set('S07_patient_class_CI',{**key,'label':lab},vals,classmetrics)
                for l,lab in enumerate(nine):ci_set('S07_patient_histology_CI',{**key,'label':lab},rows9[l],classmetrics)
                for i in ids:
                    mk={**section(i),'model':mod,'stage':stage}
                    m=c[i,0]
                    a,b=score(m)
                    emit('S11_section_metrics',mk,**a)
                    emit('S11_section_CT',mk,**detection(m))
                    matrix_rows('S08_section_12_counts',mk,m,LAB)
                    for l,lab in enumerate(LAB):emit('S11_section_class',mk,label=lab,**b[l])
                for unit in ['group','patient','section']:
                    ranges=[(key,ids)] if unit=='group' else [({**key,'patient':p},pat_idx[p]) for p in pats[g]] if unit=='patient' else [({**section(i),'model':mod,'stage':stage},[i]) for i in ids]
                    for ky,ii in ranges:
                        edge=edges[ii,j,k].sum(axis=0)
                        assert edge.sum()==c[ii,0].sum()
                        for band,e in zip(['other','boundary'],edge):
                            emit('S11_CT_boundary_'+unit,ky,band=band,tiles=int(e.sum()),ct_accuracy=ratio(e.trace(),e.sum()),**numbers(int(e[1,1]),int(e[1].sum()),int(e[:,1].sum())))
            for unit in ['group','patient','section']:
                key0=dict(group=g,model=mod)
                ranges=[(key0,ids)] if unit=='group' else [({**key0,'patient':p},pat_idx[p]) for p in pats[g]] if unit=='patient' else [({**section(i),'model':mod},[i]) for i in ids]
                for ky,ii in ranges:
                    n,r,a,loss,gain,switch=map(int,changes[ii,j].sum(axis=0))
                    assert a-r==gain-loss and a==counts[ii,j,1,0].sum(0).trace()
                    emit('S10_pooling_'+unit,ky,tiles=n,raw_correct=r,pool_correct=a,corrected=gain,harmed=loss,
                         wrong_to_other_wrong=switch-gain-loss,changed=switch,raw_acc=r/n,pool_acc=a/n,delta_pp=100*(a-r)/n)
    for i,j,k,e,err,tile,x,y,ref,pred in markers:
        emit('S11_CT_error_examples',section(int(i)),model=models[int(j)]['prefix'],stage=STAGES[int(k)],band=['other','boundary'][int(e)],
             errors_in_band=int(err),tile_number=int(tile),grid_x=int(x),grid_y=int(y),x_px=45*int(x),y_px=45*int(y),reference_class=ref,predicted_class=pred)
    for g in groups:
        def paired(test,model1,k1,model2,k2):
            for metric in metrics+['accuracy9','ct_precision','ct_recall','ct_f1','ct_iou','ct_exact_rate']:
                left=[];right=[]
                for p in pats[g]:
                    left.append(bypat[g,model1,k1,p][metric])
                    right.append(bypat[g,model2,k2,p][metric])
                emit('S10_paired_patient_differences',dict(group=g,contrast=test,model_a=model1,stage_a=k1,model_b=model2,stage_b=k2,metric=metric),
                     **compare(left,right))
        for run in models:paired('pooling',run['prefix'],'raw',run['prefix'],'pool')
        for stage in STAGES:
            for l in SIZES:paired('architecture','R18_'+l,stage,'R101_'+l,stage)
            for arch in ['R18_','R101_']:
                for a,b in [('5k','10k'),('10k','20k'),('5k','20k')]:
                    paired('training_size',arch+a,stage,arch+b,stage)
    for role in SCOPES[1:]:
        for run in models:
            for stage in STAGES:
                match=[r for r in data['S06_patient_roles'] if r['scope']==role and r['model']==run['prefix'] and r['stage']==stage]
                ci_set('S06_patient_roles_CI',dict(group='Development',model=run['prefix'],stage=stage,scope=role),match,metrics)
    for s in models:emit('S05_models',s)
    write(out)
if __name__=='__main__':
    if len(sys.argv) not in (1,4): raise SystemExit("summarize.py [input_dir counts.npz output_dir]")
    if len(sys.argv)==4: run(*map(Path,sys.argv[1:]))
    else: run(RESULTS,WORK/"counts.npz",WORK/"Statistics")
