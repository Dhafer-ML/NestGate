from N1_oof_misses import check_case,np,require,json
import pandas as pd, itertools, math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
N_BOOT=10000
SEED_BASE=20261228
def topk(p):
    k=min(p.size,max(16,round(.00025*p.size)))
    return float(np.partition(p.ravel(),-k)[-k:].mean())
def patients(r,i,lam=None):
    keep=True if lam is None else r.score>=lam
    p=r['pred'+str(i)]*keep
    t=r['tp'+str(i)]*keep
    neg=r.gtpx==0
    d=(2*t/(p+r.gtpx).clip(lower=1)).mask(neg)
    z=r.assign(tp=t,pred=p,neg=neg,alarm=neg&(p>0),dice=d,detected=d>=.1,positive=~neg)
    q=z.groupby(['patient','diagnosis','fold'],as_index=False).agg(
        {**{k:'sum' for k in ['gtpx','soft','tp','pred','neg','alarm','positive']},'dice':'mean','detected':'max'})
    q['recall']=q.tp/q.gtpx
    q['precision']=q.tp/q.pred.replace(0,np.nan)
    q['soft_recall']=q.soft/q.gtpx
    q['under']=q.detected&(q.recall<.5)
    return q
def ratio(a,b):return float(a/b) if b else np.nan
def stats(q):
    return dict(n=len(q),recall=q.recall.mean(),median=q.recall.median(),dice=q.dice.mean(),soft=q.soft_recall.mean(),
       pooled_recall=ratio(q.tp.sum(),q.gtpx.sum()),precision=ratio(q.tp.sum(),q.pred.sum()),alarms=q.alarm.sum(),
       negatives=q.neg.sum(),alarm_rate=ratio(q.alarm.sum(),q.neg.sum()),detected=q.detected.sum(),
       under=q.under.sum(),under_fraction=ratio(q.under.sum(),q.detected.sum()),covered50=(q.recall>=.5).sum(),covered90=(q.recall>=.9).sum())
def groups(q):
    yield 'all',q
    yield from q.groupby('diagnosis')
def signflip_p(d):
    d = np.asarray(d, float); n = len(d); obs = abs(d.mean())
    if n <= 20:
        signs = np.array(list(itertools.product([-1, 1], repeat=n)))
        return float((np.abs((signs * d).mean(1)) >= obs - 1e-12).mean())
    rng = np.random.default_rng(1); s = rng.choice([-1, 1], (200000, n))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())

def boot_ci(d, n=N_BOOT, seed=SEED_BASE):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1); return float(np.quantile(m, .025)), float(np.quantile(m, .975))

def compare(rows,arm,out):
    curves=[];tables={};primary=[]
    for a,r in rows.items():
        for i in [1,2,5,10,20,30,40,50,60,70,90]:
            q=patients(r,i)
            for name,v in groups(q):curves.append(dict(arm=a,tau=i/100,group=name,**stats(v)))
            if i==30:
                tables[a]=q.set_index('patient').sort_index()
                primary.append(q.assign(arm=a))
    c=pd.DataFrame(curves)
    c.to_csv(out/'thresholds.csv',index=False)
    pd.concat(primary).to_csv(out/'patients.csv',index=False)
    x,y=tables['A'],tables[arm]
    require(x.index.equals(y.index) and x[['diagnosis','fold','gtpx']].equals(y[['diagnosis','fold','gtpx']]),'Unpaired')
    z=x[['diagnosis','fold']].assign(reference=x.recall,intervention=y.recall,delta=y.recall-x.recall,dice_delta=y.dice-x.dice)
    z.to_csv(out/'paired.csv')
    z.groupby(['diagnosis','fold']).delta.agg(['count','mean','median']).to_csv(out/'folds.csv')
    m=z[z.diagnosis=='malignant'].copy()
    d=m.delta.to_numpy()
    m['leave_one_out_gain']=(d.sum()-d)/(len(d)-1)
    m.to_csv(out/'malignant.csv')
    low,high=boot_ci(d)
    p=signflip_p(d)
    dp=stats(y)['precision']-stats(x)['precision']
    df=stats(y)['alarm_rate']-stats(x)['alarm_rate']
    db=z[z.diagnosis=='benign'].dice_delta.mean()
    chosen=arm if d.mean()>=.03 and dp>=-.01 and db>=-.01 and df<=.01 else 'A'
    r=rows[chosen]
    neg=np.sort(r.score[r.gtpx==0].to_numpy())
    rank=math.ceil(.9*(len(neg)+1))
    require(rank<=len(neg),'Insufficient negatives')
    lam=float(neg[rank-1])
    cal=[]
    for i in [30,40,50,60,70]:
        q=patients(r,i,lam)
        for name,v in groups(q):cal.append(dict(tau=i/100,group=name,**stats(v)))
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    best=max((s for s in cal if s['group']=='all'),key=lambda s:s['dice'])
    patients(r,round(best['tau']*100),lam).to_csv(out/'calibrated_patients.csv',index=False)
    decision=dict(arm=chosen,tau=best['tau'],presence_threshold=lam,rank_one_based=rank,comparison='>=',negative_slices=len(neg),
        gain=float(d.mean()),ci95=[low,high],signflip=p,precision_delta=dp,alarm_delta=df,benign_dice_delta=db,
        scope='development only; independent validation required')
    (out/'candidate.json').write_text(json.dumps({k:None if isinstance(v,float) and not np.isfinite(v) else v for k,v in decision.items()},indent=2))
    fig,ax=plt.subplots(1,2,figsize=(11,4.8))
    for j,(a,b) in enumerate(zip(m.reference,m.intervention)):
        ax[0].plot([0,1],[a,b],'-o',color='#087e80' if b>=a else '#bb5033',alpha=.72)
    ax[0].set(xticks=[0,1],xticklabels=['A',arm],ylim=(0,1.02),ylabel='Patient tumour pixel recall',title='Malignant patients at 0.30')
    for a in rows:
        k=c[(c.arm==a)&(c.group=='malignant')]
        ax[1].plot(k.tau,k.recall,'o-',label=a)
    ax[1].set(xlabel='Pixel threshold',ylabel='Mean recall',title='Ungated malignant OOF');ax[1].legend()
    fig.tight_layout();fig.savefig(out/'coverage.png',dpi=300);plt.close(fig)
    (out/'RESULTS.md').write_text(f"""# Development results only
Five patient-disjoint folds, {len(x)} patients, {len(m)} malignant. At 0.30 without gating,
mean malignant patient recall was {m.reference.mean():.4f} for A and {m.intervention.mean():.4f} for {arm}.
The paired change was {100*d.mean():+.2f} percentage points (patient percentile bootstrap 95% interval
{100*low:+.2f} to {100*high:+.2f}, 10,000 resamples, exploratory two-sided sign-flip p={p:.5g}).
{sum(d>0)} improved, {sum(d<0)} worsened and {sum(d==0)} tied.
Pooled precision changed by {100*dp:+.2f} points, benign macro Dice by {100*db:+.2f} points and
negative-slice alarm rate by {100*df:+.2f} points. Development candidate {chosen}.
OOF calibration selected tau={best['tau']} and lambda={lam!r} using >=.
Observed calibrated alarms {best['alarms']}/{best['negatives']}.
Selection and calibration used these same OOF data. No independent estimate or clinical guarantee.
""",encoding='utf8')
    return decision
def build(root,arm,data,folder,mask):
    out=root/'paper';out.mkdir(exist_ok=True)
    rows={};hist=[];exposure=[]
    for a in ['A',arm]:
        records=[]
        for i in range(5):
            fd=folder(root,a,i)
            for e in range(150):
                obj=json.loads((fd/f'epoch_{e:03}.json').read_text())
                for patient,counts in obj.pop('patients').items():exposure.append([a,i,e,patient,*counts])
                hist.append(dict(arm=a,fold=i,**obj))
        for c,x in data.items():
            i=int(x['oof_fold'])-1
            g=mask(c,x)
            with np.load(folder(root,a,i)/'validation'/(c+'.npz'),allow_pickle=False) as z:p=z['probabilities'].astype('float32')
            if p.ndim==4 and p.shape[1]==1:p=p[:,0]
            require(p.shape==(2,*g.shape) and p.min()>=0 and p.max()<=1,c)
            records.append(dict(case=c,patient=x['patient_id'],diagnosis=x['patient_diagnosis'],fold=i,
                gtpx=int(g.sum()),soft=float(p[1][g].sum(dtype='float64')),score=topk(p[1]),**check_case(g,p[1],p[0])))
        rows[a]=pd.DataFrame(records)
        rows[a].to_csv(out/f'slices_{a}.csv',index=False)
        rows[a].groupby('diagnosis')[['gt','tp','pred','fn','empty','wrong','near','far','fn_env','fn_low','fn_env_low']].sum().to_csv(out/f'misses_{a}.csv')
    h=pd.DataFrame(hist)
    h['patches_per_s']=1000/h.seconds
    h.to_csv(out/'epochs.csv',index=False)
    h.groupby(['arm','fold'])[['seconds','patches_per_s','peak_allocated_MiB']].agg(['mean','median','max']).to_csv(out/'performance.csv')
    pd.DataFrame(exposure,columns='arm fold epoch patient draws positive_draws positive_patches tumour_pixels'.split()).to_csv(out/'exposure.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,a in zip(axes,rows):
        h[h.arm==a].groupby('epoch')[['train','internal']].mean().plot(ax=ax,title=a+' within-arm loss')
    fig.tight_layout();fig.savefig(out/'loss.png',dpi=300);plt.close(fig)
    print(compare(rows,arm,out));print('Saved:',out)
