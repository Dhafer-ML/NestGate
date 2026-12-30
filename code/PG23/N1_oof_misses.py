"""CPU diagnosis only. Run from project root, or pass its path as argument."""
import sys, csv, hashlib, json
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image

def require(cond, msg):
    if not cond:
        raise ValueError(msg)

def check_case(g,p,e):
    # Mutually exclusive misses at the original 0.30 threshold.
    pred=p>=.30
    tp=g & pred
    fn=g & ~pred
    row=dict(gt=int(g.sum()),tp=int(tp.sum()),pred=int(pred.sum()),fn=int(fn.sum()))
    row['empty']=row['wrong']=row['near']=row['far']=0
    if not pred.any():
        row['empty']=row['fn']
    elif not tp.any():
        row['wrong']=row['fn']
    elif fn.any():
        dist=distance_transform_edt(~tp)
        row['near']=int((fn & (dist<=5)).sum())
        row['far']=row['fn']-row['near']
    row['fn_env']=int((fn & (e>=.5)).sum())
    row['fn_low']=int((fn & (p<.01)).sum())
    row['fn_env_low']=int((fn & (p<.01) & (e>=.5)).sum())
    for i in [1,2,5,10,20,30,40,50,60,70,90]:
        m=p>=i/100
        row[f'tp{i}']=int((g&m).sum())
        row[f'pred{i}']=int(m.sum())
        row[f'alarm{i}']=int(not g.any() and m.any())
    require(sum(row[k] for k in ('empty','wrong','near','far'))==row['fn'],'partition')
    return row

def save(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def run(root):
    base=root/'parotid_nnunet_v21_full/cohort_v2_verified/nnUNet'
    ds='Dataset703_PGTumourRegions'
    hist=base/'results'/ds/'nnUNetTrainer_PGSafeV21__nnUNetPlans__2d'
    lock=root/'parotid_patientlevel_locked_v2/fd1bee3cb3e9_quarantine_B070_20261226_022032_323852/verified_only'
    f=lock/'train_only_oof_manifest.csv'
    require(hashlib.sha256(f.read_bytes()).hexdigest()=='f69fdf38e993a5b87fc4a0fdd9fbc48f961918a8dcb5d76e4a7ca708758d06fd','manifest mismatch')
    with f.open(encoding='utf-8-sig',newline='') as stream:
        r=list(csv.DictReader(stream))
    folds=json.loads((base/'preprocessed'/ds/'splits_final.json').read_text(encoding='utf-8-sig'))
    cases={Path(x['images']).stem:x for x in r}
    require(len(cases)==len(r)==1247 and len(folds)==5,'cohort')
    require(all(x['split']=='train' and x['patient_id']!='B070' and int(x['oof_fold']) in range(1,6) for x in r),'split')
    require(len({(x['patient_id'],x['oof_fold']) for x in r})==len({x['patient_id'] for x in r})==112,'grouping')
    for i,s in enumerate(folds):
        hold={c for c,x in cases.items() if int(x['oof_fold'])==i+1}
        require(hold==set(s['val']) and set(cases)-hold==set(s['train']),'fold mismatch')
    src=root/'DATASET_PG_LEAKAGE_SAFE'
    rows=[]
    for c,x in cases.items():
        i=int(x['oof_fold'])-1
        mask=(src/x['masks_tumor']).resolve()
        require(mask.parent==(src/'verified_only/train/masks_tumor').resolve() and mask.stem==c,'mask path')
        with Image.open(mask) as im:
            a=np.asarray(im)
        require(a.ndim==2 and np.isin(a,[0,255]).all(),'mask values')
        with np.load(hist/f'fold_{i}'/'validation'/(c+'.npz'),allow_pickle=False) as z:
            p=z['probabilities'].astype(np.float32)
        if p.ndim==4 and p.shape[1]==1:
            p=p[:,0]
        require(p.shape==(2,*a.shape) and p.min()>=0 and p.max()<=1,c)
        rows.append(dict(patient=x['patient_id'],diagnosis=x['patient_diagnosis'],fold=i,case=c,**check_case(a==255,p[1],p[0])))
    pts=[]
    for pid in sorted({x['patient'] for x in rows}):
        rr=[x for x in rows if x['patient']==pid]
        totals={k:sum(x[k] for x in rr) for k in list(rows[0])[4:]}
        t=dict(patient=pid,diagnosis=rr[0]['diagnosis'],fold=rr[0]['fold'],neg=sum(x['gt']==0 for x in rr),**totals)
        for k in ['empty','wrong','near','far','fn_env','fn_low','fn_env_low']:
            t[k+'_share_fn']=t[k]/t['fn'] if t['fn'] else ''
        pts.append(t)
    curves=[]
    for dx in ['all','malignant','benign']:
        sub=[x for x in pts if dx=='all' or x['diagnosis']==dx]
        for i in [1,2,5,10,20,30,40,50,60,70,90]:
            tp=sum(t[f'tp{i}'] for t in sub)
            pred=sum(t[f'pred{i}'] for t in sub)
            curves.append(dict(group=dx,tau=i/100,macro_recall=np.mean([t[f'tp{i}']/t['gt'] for t in sub if t['gt']]),precision=tp/pred if pred else '',alarms=sum(t[f'alarm{i}'] for t in sub),neg=sum(t['neg'] for t in sub)))
    out=root/'N1_OOF_MISSES'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    for name,data in [('slices',rows),('patients',pts),('curves',curves)]:
        save(out/(name+'.csv'),data)
    print(out)
    print([x for x in curves if x['group']=='malignant' and x['tau'] in (.05,.1,.3)])

if __name__=='__main__':
    run(Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve())
