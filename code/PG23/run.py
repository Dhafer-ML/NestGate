import os,sys,shutil,time,subprocess,json,platform,hashlib,argparse,importlib.metadata as md
from pathlib import Path
import psutil
from N1_oof_misses import require,np,Image,csv
HERE=Path(__file__).resolve().parent
PROJECT=Path(os.environ.get('PG_PROJECT',r'C:\Users\Tabor2021\anaconda3\Pretoid Dataset Models')).resolve()
BASE=PROJECT/'parotid_nnunet_v21_full/cohort_v2_verified/nnUNet'
DS='Dataset703_PGTumourRegions'
PRE=BASE/'preprocessed'/DS
LOCK=PROJECT/'parotid_patientlevel_locked_v2/fd1bee3cb3e9_quarantine_B070_20261226_022032_323852/verified_only'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def write(p,v):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,indent=2,allow_nan=False),encoding='utf8')
    os.replace(t,p)
def mask(c,x,split='train'):
    src=PROJECT/'DATASET_PG_LEAKAGE_SAFE'
    p=(src/x['masks_tumor']).resolve()
    require(p.parent==(src/'verified_only'/split/'masks_tumor').resolve() and p.stem==c,'Mask path')
    with Image.open(p) as im:a=np.asarray(im)
    require(a.ndim==2 and ((a==0)|(a==255)).all(),c)
    return a==255
def cohort(root):
    f=LOCK/'train_only_oof_manifest.csv'
    require(digest(f)=='f69fdf38e993a5b87fc4a0fdd9fbc48f961918a8dcb5d76e4a7ca708758d06fd','OOF SHA256')
    with f.open(encoding='utf-8-sig',newline='') as stream:r=list(csv.DictReader(stream))
    ft=LOCK/'manifest_train.csv'
    require(digest(ft)=='dcdb87e06e1681b7e1ffaeaa6a9f4d30fd83610dd9a654fdd9190e8c6509ce49','Training manifest')
    folds={x['images']:x for x in r}
    with ft.open(encoding='utf-8-sig',newline='') as stream:train=list(csv.DictReader(stream))
    require(len(train)==len(r)==len(folds) and all(folds[x['images']]['patient_id']==x['patient_id'] for x in train),'OOF mapping')
    r=[dict(x,oof_fold=folds[x['images']]['oof_fold']) for x in train]
    data={Path(x['images']).stem:x for x in r}
    require(len(data)==len(r)==1247,'Cohort')
    require(all(x['split']=='train' and x['patient_id']!='B070' for x in r),'Train only')
    splits=json.loads((PRE/'splits_final.json').read_text())
    require(len(splits)==5,'Folds')
    for i,s in enumerate(splits):
        val={c for c,x in data.items() if int(x['oof_fold'])==i+1}
        require(val==set(s['val']) and set(data)-val==set(s['train']),'Fold mismatch')
    plan=json.loads((PRE/'nnUNetPlans.json').read_text())['configurations']['2d']
    require(plan['batch_size']==4 and plan['patch_size']==[896,1024],'Plan mismatch')
    folder=PRE/plan['data_identifier']
    require({p.stem for p in folder.glob('*.npz')}==set(data),'Preprocessed cases')
    meta={}; h=hashlib.sha256(); unpack=0
    for c,x in sorted(data.items()):
        g=mask(c,x)
        with Image.open(BASE/'raw'/DS/'labelsTr'/(c+'.png')) as im:
            require(np.array_equal(np.asarray(im)==2,g),'Raw label mismatch '+c)
        h.update(c.encode());h.update(g.tobytes())
        meta[c]=[x['patient_id'],x['patient_diagnosis'],int(g.any()),int(x['oof_fold'])-1]
        require(meta[c][2]==(x['slice_class']!='normal') and 0<=meta[c][3]<5,c)
        require((folder/(c+'.pkl')).is_file(),c)
        unpack+=int(all((folder/(c+s)).exists() for s in ['.npy','_seg.npy']))
    pts={(p,d,k) for p,d,t,k in meta.values()}
    require(len(pts)==len({p for p,d,k in pts})==112 and sum(d=='malignant' for p,d,k in pts)==15 and sum(v[2] for v in meta.values())==1024,'Patient counts')
    require(len({p for p,d,t,k in meta.values() if t})==112,'Positive patient denominator')
    print('Train only: 112 patients / 1247 slices. Unpacked pairs:',unpack)
    return data,meta,dict(masks=h.hexdigest(),manifest=digest(f),train=digest(ft),**{s:digest(PRE/s) for s in ['nnUNetPlans.json','splits_final.json','dataset.json']})
def sensor():
    s=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],timeout=6,text=True)
    t,u,m,n=map(int,s.strip().split(','))
    require(0<t<110,'Invalid temperature')
    return t,u,m,n
def watch(root,env,job,cmd):
    log=root/(job+'.log')
    cool=root/'cooling'
    stamp=time.time()
    with log.open('a',encoding='utf8') as out,(root/'hardware.csv').open('a') as hw:
        require(sensor()[0]<=70,'Cool GPU to <=70 C before start')
        p=subprocess.Popen(cmd,cwd=root,env=env,stdout=out,stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                try:
                    t,u,m,n=sensor()
                    require(t<80,'GPU reached 80 C')
                except Exception as e:
                    write(root/'THERMAL_STOP.json',dict(reason=str(e),time=time.time()))
                    raise
                hw.write(f'{time.time()},{job},{t},{u},{m},{n},{psutil.virtual_memory().available}\n');hw.flush()
                if t>=75:cool.touch()
                if t<=70:cool.unlink(missing_ok=True)
                if (root/'STOP_REQUEST.txt').exists():raise InterruptedError('Stop requested')
                if time.time()-stamp>60:
                    print(job,t,'C',u,'% GPU',m,'MiB',time.ctime(),flush=True);stamp=time.time()
                time.sleep(2)
        finally:
            if p.poll() is None:
                try:
                    proc=psutil.Process(p.pid); children=proc.children(recursive=True)
                    proc.kill()
                    for child in children:
                        try:child.kill()
                        except psutil.NoSuchProcess:pass
                except psutil.NoSuchProcess:pass
                p.wait()
            cool.unlink(missing_ok=True)
    require(p.returncode==0,'Training failed. See '+str(log)+'\n'+log.read_bytes()[-2000:].decode(errors='replace'))
def folder(root,a,i):
    return root/'results'/DS/f'PG23{a}__nnUNetPlans__2d'/f'fold_{i}'
def validate(root,env,meta):
    from report import pd,patients,stats,groups,topk,check_case
    paper=root/'paper'
    frozen=json.loads((paper/'candidate.json').read_text())
    a=frozen['arm']
    fn=LOCK/'manifest_val.csv'
    require(digest(fn)=='d8c5fae774e29201f06e241d3d97b911f2666efa60998beb603f915adbee58b0','Validation manifest')
    with fn.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    data={Path(x['images']).stem:x for x in raw}
    ids={x['patient_id'] for x in raw}
    require(len(data)==len(raw)==274 and len(ids)==25 and not ids.intersection(v[0] for v in meta.values()) and all(x['split']=='val' for x in raw),'Validation split')
    src=BASE/'raw'/DS/'imagesVal'
    require({c+'_0000.png' for c in data}=={p.name for p in src.glob('*.png')},'Validation files')
    for i in range(5):
        d=folder(root,a,i)
        require(digest(d/'checkpoint_final.pth')==json.loads((d/'verified.json').read_text())['sha256'],'Checkpoint')
    dst=root/('validation_'+a)
    cmd=[sys.executable,'-c','from nnunetv2.inference.predict_from_raw_data import predict_entry_point;predict_entry_point()','-i',str(src),'-o',str(dst),'-d','703','-c','2d','-tr','PG23'+a,'-p','nnUNetPlans','-f','0','1','2','3','4','--save_probabilities','-device','cuda','-npp','2','-nps','2']
    watch(root,env,'validation_'+a,cmd)
    records=[]
    for c,x in data.items():
        g=mask(c,x,'val')
        with np.load(dst/(c+'.npz'),allow_pickle=False) as z:p=z['probabilities'].astype('float32')
        if p.ndim==4 and p.shape[1]==1:p=p[:,0]
        require(p.shape==(2,*g.shape) and p.min()>=0 and p.max()<=1,c)
        records.append(dict(case=c,patient=x['patient_id'],diagnosis=x['patient_diagnosis'],fold=-1,
               gtpx=int(g.sum()),soft=float(p[1][g].sum(dtype='float64')),score=topk(p[1]),**check_case(g,p[1],p[0])))
    r=pd.DataFrame(records)
    r.to_csv(paper/'validation_slices.csv',index=False)
    summary=[]
    for mode,i,lam in [('raw',30,None),('frozen',round(100*frozen['tau']),frozen['presence_threshold'])]:
        q=patients(r,i,lam)
        q.to_csv(paper/('validation_'+mode+'.csv'),index=False)
        for name,v in groups(q):summary.append(dict(arm=a,mode=mode,group=name,**stats(v)))
    pd.DataFrame(summary).to_csv(paper/'validation_summary.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False))

def main(root,args):
    require(sys.version_info>=(3,10) and md.version('nnunetv2')=='2.5.1','Requires Python >=3.10, nnunetv2 2.5.1')
    require(not (root/'THERMAL_STOP.json').exists() and not (root/'STOP_REQUEST.txt').exists(),'Review stop files first')
    require(not (root/'cooling').exists(),'Review stale cooling marker')
    print('GPU 0 (temp/util/used/total)',sensor(),flush=True)
    data,meta,hashes=cohort(root)
    lib=root/'lib';dest=lib/'nnunetv2'
    src=Path(md.distribution('nnunetv2').locate_file('nnunetv2'))
    target=dest/'training/nnUNetTrainer/PGResearch.py'
    if not target.exists():
        shutil.copytree(src,dest,ignore=shutil.ignore_patterns('__pycache__'),dirs_exist_ok=True)
        shutil.copy2(HERE/'PGResearch.py',target)
    require(digest(target)==digest(HERE/'PGResearch.py'),'Trainer changed. Use a new run ID')
    cpus=len(psutil.Process().cpu_affinity()) if hasattr(psutil.Process(),'cpu_affinity') else os.cpu_count()
    workers=args.workers or max(1,min(8,cpus-2,int(psutil.virtual_memory().available/2**30/2.5)))
    env=dict(os.environ,PG23_ROOT=str(root),PYTHONPATH=str(lib),CUDA_VISIBLE_DEVICES='0',CUDA_DEVICE_ORDER='PCI_BUS_ID',
        nnUNet_raw=str(BASE/'raw'),nnUNet_preprocessed=str(BASE/'preprocessed'),nnUNet_results=str(root/'results'),
        nnUNet_compile='f',nnUNet_n_proc_DA=str(workers),nnUNet_def_n_proc=str(min(4,workers)),PYTHONUNBUFFERED='1',
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg')
    if (root/'cases.json').exists():
        require(json.loads((root/'cases.json').read_text())==meta,'Changed cases')
    else:write(root/'cases.json',meta)
    check="""import torch, pandas, matplotlib, nnunetv2
from nnunetv2.training.nnUNetTrainer.PGResearch import check_losses
print(nnunetv2.__file__)
check_losses()
from nnunetv2.run.run_training import get_trainer_from_args
for a in 'A'+sysarm:
    t=get_trainer_from_args('703','2d',0,'PG23'+a,use_compressed=True,device=torch.device('cpu'))
    t._build_loss()
if not torch.cuda.is_available():raise RuntimeError('No CUDA')
print(torch.cuda.get_device_name(),torch.__version__,torch.version.cuda,torch.backends.cudnn.version())"""
    check=check.replace('sysarm',repr(args.arm))
    info=subprocess.check_output([sys.executable,'-c',check],env=env,cwd=root,text=True)
    print(info,'Run:',root)
    cfg=dict(arm=args.arm,inputs=hashes,code={p.name:digest(p) for p in HERE.glob('*.py')},python=sys.version,torch=md.version('torch'),nnunet='2.5.1',device=info.splitlines()[-1],epochs=150,folds=5,seed=20261228,workers=workers)
    const=root/'protocol.json'
    if const.exists():
        old=json.loads(const.read_text(encoding='utf8'))
        cfg['workers']=old['workers']
        require(cfg==old,'Protocol changed. Use --id with a new name')
        if not args.workers:env['nnUNet_n_proc_DA']=str(old['workers'])
        else:require(args.workers==old['workers'],'Use a new ID for different worker counts')
    elif args.train:
        write(const,cfg)
        (root/'code').mkdir(exist_ok=True)
        for p in HERE.glob('*.py'):shutil.copy2(p,root/'code'/p.name)
    write(root/'machine.json',dict(cpu=platform.processor(),logical=cpus,physical=psutil.cpu_count(logical=False),ram_bytes=psutil.virtual_memory().total,gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True)))
    (root/'environment.txt').write_text(platform.platform()+'\n'+info+'\n'+'\n'.join(sorted(str(m.metadata['Name'])+'=='+m.version for m in md.distributions())),encoding='utf8')
    free=shutil.disk_usage(root).free/2**30
    print('Workers:',env['nnUNet_n_proc_DA'])
    print('Preflight passed. Free GiB:',round(free,1),flush=True)
    if args.validation:
        require(not args.train and const.exists(),'Run training separately first')
        validate(root,env,meta)
        return
    if not args.train:return
    if not (root/'hardware.csv').exists():(root/'hardware.csv').write_text('unix,job,temp_C,util_pct,used_MiB,total_MiB,available_RAM_bytes\n')
    for i in range(1 if args.pilot else 5):
        for a in ('A'+args.arm)[::1 if i%2==0 else -1]:
            fd=folder(root,a,i);job=f'{a}_{i}'
            want={k for k,v in meta.items() if v[3]==i}
            complete=lambda: {p.stem for p in (fd/'validation').glob('*.npz') if p.stat().st_size>0}==want
            final=(fd/'checkpoint_final.pth').exists()
            if final and complete() and (fd/'verified.json').exists():
                require(digest(fd/'checkpoint_final.pth')==json.loads((fd/'verified.json').read_text())['sha256'],'Checkpoint changed')
                continue
            require(shutil.disk_usage(root).free>8*2**30,'Free at least 8 GiB for next job')
            cmd=[sys.executable,'-c','from nnunetv2.run.run_training import run_training_entry;run_training_entry()','703','2d',str(i),'-tr','PG23'+a,'-p','nnUNetPlans','-device','cuda','--npz','--use_compressed']
            if final:cmd+=['--val']
            elif (fd/'checkpoint_latest.pth').exists():cmd+=['--c']
            print('Starting',job,flush=True)
            with (root/'commands.jsonl').open('a') as f:f.write(json.dumps([time.time(),cmd,env['nnUNet_n_proc_DA']])+'\n')
            while sensor()[0]>70:
                require(not (root/'STOP_REQUEST.txt').exists(),'Stopped');time.sleep(5)
            watch(root,env,job,cmd)
            require(complete() and (fd/'checkpoint_final.pth').exists(),'Incomplete validation')
            write(fd/'verified.json',dict(sha256=digest(fd/'checkpoint_final.pth'),cases=len(want)))
    if args.pilot:print('Pilot done. Run full to continue.');return
    from report import build
    build(root,args.arm,data,folder,mask)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--validation',action='store_true')
    parser.add_argument('--train',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--arm',choices=list('TDMP'),default='T')
    parser.add_argument('--workers',type=int,choices=range(1,13))
    parser.add_argument('--id',default='01')
    args=parser.parse_args()
    require(args.id.isalnum() and len(args.id)<=8,'Short alphanumeric ID')
    root=PROJECT/'PG23runs'/(args.arm+args.id)
    require(BASE.exists(),'Missing V21 project. Check PG_PROJECT')
    root.mkdir(exist_ok=True,parents=True)
    import msvcrt
    with (PROJECT/'PG23runs/gpu.lock').open('a+b') as f:
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        main(root,args)
