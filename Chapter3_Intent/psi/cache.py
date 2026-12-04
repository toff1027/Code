import argparse,hashlib,json,time
from pathlib import Path
import torch
from core import Inputs,load_base
from protocol import read,save

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--model',required=True);p.add_argument('--frames',type=int,required=True);a=p.parse_args()
    root=Path(a.root);rows=read(root/'manifest.jsonl');torch.set_num_threads(3)
    model=load_base(a.model).cuda().eval();model.requires_grad_(False);inputs=Inputs(a.model,root,a.frames);global_h=[];seq=[];start=time.time();tokens=[]
    with torch.inference_mode():
        for i,row in enumerate(rows):
            ins,_=inputs.pack(row);h,s=inputs.representations(model,ins);global_h.append(h[0].cpu());seq.append(s[0].cpu());tokens.append(ins['input_ids'].shape[1])
            if (i+1)%100==0:print(i+1,len(rows),time.time()-start,flush=True)
    cache={'keys':[r['sample_key'] for r in rows],'global':torch.stack(global_h),'sequence':torch.stack(seq),'frames':a.frames,'indices':inputs.indices,
        'manifest_sha256':hashlib.sha256((root/'manifest.jsonl').read_bytes()).hexdigest()}
    torch.save(cache,root/f'cache_{a.frames}.pt')
    save(root/f'cache_{a.frames}_audit.json',{'frames':a.frames,'samples':len(rows),'tokens_min':min(tokens),'tokens_max':max(tokens),'tokens_mean':sum(tokens)/len(tokens),'seconds':time.time()-start,'frozen':True})
    (root/f'CACHE_{a.frames}_STATUS').write_text('COMPLETED')

if __name__=='__main__':main()
