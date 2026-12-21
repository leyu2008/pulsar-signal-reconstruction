"""Train on train only; early stop on fixed validation masks. Does not use test targets for fitting or selection."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import torch
from dataset import batch,load,CONDITIONS
from models import Reconstructor


def validate(model,profiles,device):
    # All six conditions equally weighted, validation masks fixed across epochs/models.
    losses=[]
    with torch.no_grad():
        for k,condition in enumerate(CONDITIONS):
            x,y,m=batch(profiles,9100+k,condition)
            values=[]
            for start in range(0,len(x),64):
                xx=torch.from_numpy(x[start:start+64]).to(device)
                yy=torch.from_numpy(y[start:start+64]).to(device)
                hidden=torch.from_numpy(~m[start:start+64]).to(device)
                error=(model(xx)-yy).square()
                values.extend(((error*hidden).sum(1)/hidden.sum(1)).cpu().tolist())
            losses.append(np.mean(values))
    return float(np.mean(losses))


def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,default=Path('data/processed/v1/profiles.npz'))
    p.add_argument('--out',type=Path,required=True); p.add_argument('--model',choices=['mlp','cnn'],default='cnn')
    p.add_argument('--no-mask',action='store_true'); p.add_argument('--epochs',type=int,default=30)
    p.add_argument('--patience',type=int,default=5); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu'); p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.epochs<1: p.error('epochs must be positive')
    if a.out.exists(): raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    torch.set_num_threads(4); torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.use_deterministic_algorithms(True)
    profiles,split,_=load(a.data)
    train=profiles[split=='train']; val=profiles[split=='validation']
    if a.smoke: train=train[:256]; val=val[:128]
    model=Reconstructor(a.model,not a.no_mask).to(a.device)
    opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    config={**vars(a),'data':str(a.data),'out':str(a.out),'torch':str(torch.__version__),
            'python':platform.python_version(),'parameters':sum(v.numel() for v in model.parameters()),
            'dataset_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),
            'training_samples':len(train),'validation_samples':len(val),
            'criterion':'mean per-profile concealed normalized MSE; six fixed validation conditions',
            'test_evaluated':False}
    (a.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    best=float('inf'); stale=0; history=[]
    for epoch in range(a.epochs):
        model.train(); x,y,m=batch(train,a.seed+1000+epoch)
        order=np.random.default_rng(a.seed+epoch).permutation(len(train)); losses=[]
        for ids in [order[i:i+64] for i in range(0,len(order),64)]:
            xx=torch.from_numpy(x[ids]).to(a.device); yy=torch.from_numpy(y[ids]).to(a.device)
            hidden=torch.from_numpy(~m[ids]).to(a.device)
            opt.zero_grad(); error=(model(xx)-yy).square()
            loss=((error*hidden).sum(1)/hidden.sum(1)).mean()
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval(); score=validate(model,val,a.device)
        row=dict(epoch=epoch+1,train_mse=float(np.mean(losses)),validation_mse=score)
        history.append(row); print(row,flush=True)
        if score<best:
            best=score; stale=0
            torch.save(dict(state_dict=model.state_dict(),config=config,epoch=epoch+1,validation_mse=score),a.out/'best.pt')
        else: stale+=1
        with (a.out/'history.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader(); w.writerows(history)
        if stale>=a.patience: break
    (a.out/'complete.json').write_text(json.dumps(dict(best_validation_mse=best,epochs=len(history),smoke=a.smoke,test_evaluated=False),indent=2)+'\n')

if __name__=='__main__': main()
