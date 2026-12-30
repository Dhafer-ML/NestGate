"""nnU-Net 2.5.1 single GPU research trainers. Loaded from the private run copy."""
import os, time, random, json, importlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import collections

def weights(keys,meta,arm):
    st=[(meta[k][1],meta[k][2]) for k in keys]
    pairs=[(s,meta[k][0]) for s,k in zip(st,keys)]
    ns=collections.Counter(st)
    njs=collections.Counter(pairs)
    js=collections.Counter(s for s,j in njs)
    if arm=='D':
        w=np.array([ns[s]/js[s]/njs[s,j] for s,j in pairs],dtype=float)
    elif arm=='M':
        w=np.array([2. if s==('malignant',1) else 1. for s in st])
    else:
        w=np.ones(len(keys))
    return w/w.sum()

class Asymmetric(nn.Module):
    def __init__(self,batch,beta=.7):
        super().__init__()
        self.batch=batch
        self.beta=beta
    def forward(self,x,y,loss_mask=None):
        p=x.float().sigmoid()
        y=y.float()
        dims=tuple(range(2,x.ndim))
        if self.batch:
            dims=(0,)+dims
        if loss_mask is not None:
            p=p*loss_mask
            y=y*loss_mask
        tp=(p*y).sum(dims)
        fp=p.sum(dims)-tp
        fn=y.sum(dims)-tp
        # The envelope matches native Dice, including its 1e-5 smoothing.
        b=p.new_tensor([.5,self.beta])
        return -((2*tp+1e-5)/(2*(tp+(1-b)*fp+b*fn)+1e-5)).mean()

class Auxiliary(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base
    def forward(self,x,y):
        v=self.base(x,y)
        if isinstance(x,(tuple,list)):
            x,y=x[0],y[0]
        g=y[:,1].float()
        n=g.flatten(1).sum(1)
        pos=(F.softplus(-x[:,1].float())*g).flatten(1).sum(1)/n.clamp_min(1)
        return v+.1*pos.sum()/(n>0).sum().clamp_min(1)

def check_losses():
    for batch in [False,True]:
        for val in [0,1,2]:
            x=torch.linspace(-14,14,256).reshape(2,2,8,8).requires_grad_()
            y=torch.zeros_like(x)
            if val==1: y.fill_(1)
            if val==2: y[:,:,3:5]=1
            ax=(0,2,3) if batch else (2,3)
            p=x.sigmoid()
            ref=-((2*(p*y).sum(ax)+1e-5)/(p.sum(ax)+y.sum(ax)+1e-5)).mean()
            torch.testing.assert_close(Asymmetric(batch,.5)(x,y),ref)
            z=Auxiliary(Asymmetric(batch))(x,y)
            z.backward()
            if not torch.isfinite(x.grad).all(): raise ValueError('gradient')
    print('Loss and gradient checks passed')

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
base=importlib.import_module('nnunetv2.training.nnUNetTrainer.nnUNetTrainer')
class PG23A(nnUNetTrainer):
    arm='A'
    def __init__(self, plans, configuration, fold, dataset_json, unpack_dataset=True, device=torch.device('cuda')):
        super().__init__(plans,configuration,fold,dataset_json,unpack_dataset,device)
        self.num_epochs=150
        self.num_iterations_per_epoch=250
        self.num_val_iterations_per_epoch=50
        self.save_every=5
        self.seed=20261228+int(fold)
        self.root23=Path(os.environ['PG23_ROOT'])
        self.meta23=json.loads((self.root23/'cases.json').read_text())
        self.halt23=self.root23/'STOP_REQUEST.txt'
        self.pause23=self.root23/'cooling'
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        torch.backends.cuda.matmul.allow_tf32=True
        torch.backends.cudnn.allow_tf32=True
        regs=[tuple(np.atleast_1d(r)) for r in self.label_manager.foreground_regions]
        if regs!=[(1,2),(2,)] or self.label_manager.ignore_label is not None:
            raise ValueError(str(regs))
    def _build_loss(self):
        loss=super()._build_loss()
        if self.arm=='T':
            inner=loss.loss if self.enable_deep_supervision else loss
            inner.dc=Asymmetric(self.configuration_manager.batch_dice)
        if self.arm=='P': return Auxiliary(loss)
        return loss
    def get_dataloaders(self):
        loader,aug=base.nnUNetDataLoader2D,base.NonDetMultiThreadedAugmenter
        calls=[]
        def make(*args,**kw):
            dl=loader(*args,**kw)
            if not calls:
                keys=list(dl.indices)
                fit={k for k,m in self.meta23.items() if m[3]!=int(self.fold)}
                if set(keys)!=fit or len(keys)!=len(fit): raise ValueError('fit keys')
                w=weights(keys,self.meta23,self.arm)
                dl.sampling_probabilities=w
                (Path(self.output_folder)/'weights.json').write_text(json.dumps(dict(zip(keys,w.tolist()))))
            calls.append(1)
            return dl
        def workers(*args,**kw):
            s=self.seed*100+50*int(kw['data_loader'] is not train_dl[0]) if train_dl else self.seed*100
            train_dl.append(kw['data_loader'])
            kw['seeds']=[s+i for i in range(kw['num_processes'])]
            return aug(*args,**kw)
        train_dl=[]
        base.nnUNetDataLoader2D,base.NonDetMultiThreadedAugmenter=make,workers
        try:
            result=super().get_dataloaders()
            if len(calls)!=2: raise RuntimeError('Unexpected loaders')
            return result
        finally:
            base.nnUNetDataLoader2D,base.NonDetMultiThreadedAugmenter=loader,aug
    def guard(self):
        while self.pause23.exists():
            if self.halt23.exists(): raise InterruptedError()
            time.sleep(.5)
        if self.halt23.exists(): raise InterruptedError()
    def on_train_epoch_start(self):
        self.ct23={}
        super().on_train_epoch_start()
    def train_step(self,batch):
        self.guard()
        target=batch['target']
        if isinstance(target,(tuple,list)):target=target[0]
        counts=(target[:,1]>0).flatten(1).sum(1).cpu().tolist()
        for k,n in zip(batch['keys'],counts,strict=True):
            pid,dx,pos,f=self.meta23[str(k)]
            a=self.ct23.setdefault(pid,[0,0,0,0])
            for i,v in enumerate([1,pos,int(n>0),int(n)]):a[i]+=v
        return super().train_step(batch)
    def validation_step(self,batch):
        self.guard()
        return super().validation_step(batch)
    def on_epoch_end(self):
        e=self.current_epoch
        log=self.logger.my_fantastic_logging
        d=dict(epoch=e,train=float(log['train_losses'][-1]),internal=float(log['val_losses'][-1]),
               seconds=float(log['epoch_end_timestamps'][-1]-log['epoch_start_timestamps'][-1]) if len(log['epoch_end_timestamps'])>e else time.time()-log['epoch_start_timestamps'][-1],
               patients=self.ct23,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        if not np.isfinite([d['train'],d['internal']]).all(): raise ValueError('Nonfinite loss')
        p=Path(self.output_folder)/f'epoch_{e:03}.json'
        t=p.with_suffix('.tmp')
        t.write_text(json.dumps(d));os.replace(t,p)
        super().on_epoch_end()
    def save_checkpoint(self,filename):
        tmp=str(filename)+'.writing'
        super().save_checkpoint(tmp)
        if Path(tmp).exists():os.replace(tmp,filename)

class PG23T(PG23A):
    arm='T'
class PG23D(PG23A):
    arm='D'
class PG23M(PG23A):
    arm='M'
class PG23P(PG23A):
    arm='P'
