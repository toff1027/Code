"""Development-only training with real microbatches and atomic resume state.
This program never opens calibrate.jsonl or test.jsonl.
"""
import argparse,gc,json,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from peft import get_peft_model_state_dict,set_peft_model_state_dict
from model_opt import Inputs,initialize,numeric
from protocol import read,save,sha,atomic_torch,development,metrics,probabilities,batches

ALGORITHM=['train_opt.py','model_opt.py','protocol.py','legacy_model.py','psi_core.py']
def cpu_tree(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu()
    if isinstance(value,dict):return {k:cpu_tree(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_tree(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_tree(v) for v in value)
    return value
def snapshot(model,heads):return {'adapter':cpu_tree(get_peft_model_state_dict(model)),'heads':cpu_tree(heads.state_dict())}
def restore(model,heads,state):set_peft_model_state_dict(model,state['adapter']);heads.load_state_dict(state['heads'],strict=True)
def exact_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,dict):return a.keys()==b.keys() and all(exact_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(exact_tree(x,y) for x,y in zip(a,b))
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    return a==b

def main():
    p=argparse.ArgumentParser()
    for k in ['root','data','model','psi','config','out']:p.add_argument('--'+k,required=True)
    p.add_argument('--resume',action='store_true');p.add_argument('--probe',action='store_true');p.add_argument('--stop-after-checkpoint',action='store_true');a=p.parse_args();out=Path(a.out)
    if not a.resume:out.mkdir(parents=True,exist_ok=False)
    else:assert (out/'resume.pt').exists(),'No valid resume checkpoint'
    (out/'STATUS').write_text('RUNNING')
    try:run(a,out)
    except Exception:
        (out/'STATUS').write_text('FAILED');(out/'error.txt').write_text(traceback.format_exc());raise

def run(a,out):
    root=Path(a.root);cfg=json.loads(Path(a.config).read_text());seed=cfg['seed'];bs=cfg['microbatch'];assert bs in [1,2,4] and 8%bs==0
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=True;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
    train,select=development(root/'data');norm=json.loads((root/'data/ego_normalizer.json').read_text());targets=json.loads((root/'data/future_train_targets.json').read_text()) if cfg['trajectory'] else {}
    if a.probe:
        # Train-only diagnostic partitions; official select/calibration/test stay unused.
        pool={0:[r for r in train if r['target']==0],1:[r for r in train if r['target']==1]}
        train=pool[0][:8]+pool[1][:8];select=pool[0][8:10]+pool[1][8:10]
    cfg.update(epochs=1 if a.probe else 3,effective_batch=8,head_lr=3e-4,weight_decay=.01,rank=16,frames=16,
        optimizer='torch.optim.AdamW, FP32 moment states',checkpoint_selection='minimum unweighted select CE; full select evaluation every quarter epoch',configuration_selection='select positive F1 at fixed0.5; then AUC then CE',
        calibration_read=False,test_read=False,probe=a.probe,train_samples=len(train),select_samples=len(select),
        algorithm_sha256={n:sha(Path(__file__).parent/n) for n in ALGORITHM},data_sha256={n:sha(root/'data'/n) for n in ['train.jsonl','select.jsonl','ego_normalizer.json','future_train_targets.json']},
        psi_adapter_sha256=sha(Path(a.psi)/'best_adapter/adapter_model.safetensors'))
    if a.resume:
        old=json.loads((out/'config.json').read_text());assert cfg==old,'Resume requires identical config, code and data'
    else:save(out/'config.json',cfg)
    model,heads=initialize(a.model,a.psi,cfg);inputs=Inputs(a.model,a.data);lora=[p for p in model.parameters() if p.requires_grad];hp=list(heads.parameters())
    optimizer=torch.optim.AdamW([{'params':lora,'lr':cfg['lora_lr']},{'params':hp,'lr':3e-4}],weight_decay=.01)
    counts=np.bincount([r['target'] for r in train],minlength=2);weights=torch.tensor(len(train)/(2*counts) if cfg['weighted'] else [1.,1.],dtype=torch.float32,device='cuda')
    start=time.time();elapsed_before=0.;start_epoch=1;start_group=0;best=float('inf');history=[];best_event=None;updates=0
    import platform,transformers,peft
    save(out/'environment.json',{'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,'host':platform.node(),'gpu':torch.cuda.get_device_name(),'visible_gpus':os.getenv('CUDA_VISIBLE_DEVICES')})
    def forward(rs):return heads(inputs.features(model,inputs.pack(rs)),*numeric(rs,norm))
    def predict(rs,stage):
        model.eval();heads.eval();pred=[]
        with torch.inference_mode():
            for i,batch in enumerate(batches(rs,bs)):
                z,_=forward(batch);pred.extend(z.float().cpu().tolist())
                if i%50==0:
                    save(out/'heartbeat.json',{'stage':stage,'done':min((i+1)*bs,len(rs)),'total':len(rs),'updated_unix':time.time()});print(json.dumps({'stage':stage,'batch':i,'total_samples':len(rs)}),flush=True)
        return np.array(pred)
    def evaluate(event):
        nonlocal best,best_event
        z=predict(select,'select_'+event);m=metrics([r['target'] for r in select],probabilities(z));history.append({'event':event,'updates':updates,**m})
        save(out/'history.json',history)
        if m['CE']<best:
            best=m['CE'];best_event=event;atomic_torch(out/'best.pt',snapshot(model,heads));save(out/'best_selection.json',{'event':event,'metrics':m,'test_read':False,'calibration_read':False})
        return m
    def checkpoint(epoch,group):
        state=snapshot(model,heads);state.update(optimizer=cpu_tree(optimizer.state_dict()),next_epoch=epoch,next_group=group,best=best,best_event=best_event,history=history,updates=updates,
            elapsed=elapsed_before+time.time()-start,rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state())
        atomic_torch(out/'resume.pt',state);save(out/'checkpoint.json',{'next_epoch':epoch,'next_group':group,'updates':updates,'atomic':True,'optimizer_rng_saved':True})
    if a.resume:
        state=torch.load(out/'resume.pt',map_location='cpu',weights_only=False);restore(model,heads,state);optimizer.load_state_dict(state['optimizer'])
        start_epoch=state['next_epoch'];start_group=state['next_group'];best=state['best'];best_event=state['best_event'];history=state['history'];updates=state['updates'];elapsed_before=state['elapsed']
        torch.set_rng_state(state['rng_cpu']);torch.cuda.set_rng_state_all(state['rng_cuda']);random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy'])
        if a.probe:
            assert exact_tree(snapshot(model,heads),{'adapter':state['adapter'],'heads':state['heads']}),'Parameter restore mismatch'
            assert exact_tree(cpu_tree(optimizer.state_dict()),state['optimizer']),'Optimizer restore mismatch'
            assert torch.equal(torch.get_rng_state(),state['rng_cpu']) and exact_tree(torch.cuda.get_rng_state_all(),state['rng_cuda'])
            save(out/'restore_verification.json',{'passed':True,'parameters_exact':True,'optimizer_exact':True,'cpu_cuda_rng_exact':True})
        del state
    else:evaluate('epoch0');checkpoint(1,0)
    for epoch in range(start_epoch,cfg['epochs']+1):
        order=list(train);random.Random(seed+100*epoch).shuffle(order);groups=list(batches(order,8));n=len(groups);checkpoints={int(np.ceil(n*q/4)) for q in [1,2,3,4]}
        for g in range(start_group,n):
            model.train();heads.train();optimizer.zero_grad(set_to_none=True);group=groups[g];loss_value=0.;aux_value=0.
            for batch in batches(group,bs):
                logits,future=forward(batch);target=torch.tensor([r['target'] for r in batch],device='cuda');ce=(F.cross_entropy(logits.float(),target,reduction='none')*weights[target]).sum()/len(group)
                aux=torch.zeros((),device='cuda')
                if cfg['trajectory']:
                    t=torch.tensor([targets[r['sample_key']]['target'] for r in batch],device='cuda');mask=torch.tensor([targets[r['sample_key']]['mask'] for r in batch],device='cuda')
                    # Per-sample normalization keeps effective weighting independent of microbatch.
                    per=(F.smooth_l1_loss(future,t,reduction='none')*mask).sum((1,2))/mask.sum((1,2)).clamp_min(1)
                    aux=per.sum()/len(group)
                loss=ce+cfg.get('trajectory_weight',.1)*aux;assert torch.isfinite(loss);loss.backward();loss_value+=float(ce.detach());aux_value+=float(aux.detach())
                del logits,future,loss,ce,aux
            norm_grad=torch.nn.utils.clip_grad_norm_(lora+hp,1.);assert torch.isfinite(norm_grad);optimizer.step();optimizer.zero_grad(set_to_none=True);updates+=1
            if updates%10==0 or a.probe:
                progress={'epoch':epoch,'group':g+1,'groups':n,'samples':min((g+1)*8,len(order)),'total_samples':len(order),'updates':updates,'classification_loss':loss_value,'auxiliary_loss':aux_value,
                    'seconds':elapsed_before+time.time()-start,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'updated_unix':time.time()}
                save(out/'progress.json',progress);save(out/'heartbeat.json',dict(stage='train',**progress));print(json.dumps(progress),flush=True)
            if g+1 in checkpoints:
                evaluate(f'epoch{epoch}_group{g+1}');checkpoint(epoch+1 if g+1==n else epoch,0 if g+1==n else g+1)
                if a.stop_after_checkpoint:
                    (out/'STATUS').write_text('PAUSED_PROBE');return
        start_group=0
    # Drop optimizer and all model references before rebuilding the chosen model.
    del optimizer,lora,hp,model;gc.collect();torch.cuda.empty_cache()
    model,heads=initialize(a.model,a.psi,cfg,train=False);state=torch.load(out/'best.pt',map_location='cpu',weights_only=True);restore(model,heads,state);del state
    z=predict(select,'best_reloaded');p=probabilities(z);m=metrics([r['target'] for r in select],p)
    assert abs(m['CE']-best)<1e-5,(m['CE'],best)
    records=[{'sample_key':r['sample_key'],'video_id':r['video_id'],'target':r['target'],'logits':v.tolist(),'p_cross':float(prob)} for r,v,prob in zip(select,z,p)]
    (out/'select_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    save(out/'metrics.json',{'select':m,'best_event':best_event,'updates':updates,'seconds':elapsed_before+time.time()-start,'peak_gib':torch.cuda.max_memory_allocated()/2**30,
        'test_read':False,'calibration_read':False,'probe':a.probe,'checkpoint_reload_verified':True})
    (out/'STATUS').write_text('COMPLETED')
if __name__=='__main__':main()
