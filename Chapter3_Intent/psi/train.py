"""Same train recipe across all arms; test cannot be passed to this program."""
import argparse,gc,hashlib,json,math,os,random,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import bitsandbytes as bnb
from peft import PeftModel
from core import Heads,Inputs,load_base,original,add_lora,variant_motion,evidence_hook,CLASSES,count
from reason_bank import reason_id
from protocol import read,save,metrics,softmax,calibrate

def main():
    p=argparse.ArgumentParser()
    for n in ['root','model','config','out']:p.add_argument('--'+n,required=True)
    p.add_argument('--probe',action='store_true');a=p.parse_args();root=Path(a.root);out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/'STATUS').write_text('RUNNING')
    try:run(a,root,out)
    except Exception:
        (out/'STATUS').write_text('FAILED');(out/'error.txt').write_text(traceback.format_exc());raise

def run(a,root,out):
    cfg=json.loads(Path(a.config).read_text());seed=cfg['seed'];torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=True
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    rows=read(root/'manifest.jsonl');groups={k:[r for r in rows if r['role']==k] for k in ['fit','select','calibrate']}
    assert len(groups['fit'])==1639 and len(groups['select'])==865 and len(groups['calibrate'])==285
    assert all(int(r['video_id'][-4:])<=146 for r in rows)
    for x in groups:
        for y in groups:
            if x!=y:assert not {r['video_id'] for r in groups[x]}&{r['video_id'] for r in groups[y]}
    cache=torch.load(root/f'cache_{cfg["frames"]}.pt',map_location='cpu',weights_only=True)
    assert cache['manifest_sha256']==hashlib.sha256((root/'manifest.jsonl').read_bytes()).hexdigest()
    index={key:i for i,key in enumerate(cache['keys'])};inputs=Inputs(a.model,root,cfg['frames'])
    heads=Heads(cfg['encoder'],cfg['query'],cache['global'].shape[-1],seed,cfg['reason']).cuda()
    cfg.update(model=a.model,counts={k:len(v) for k,v in groups.items()},manifest_sha256=cache['manifest_sha256'],code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        loss='unweighted soft vote CE',training_recipe='1 cached head warmup + 3 LoRA epochs, accum8',head_lr=3e-4,lora_lr=5e-5,rank=16,alpha=32,
        reason_weight=.2,alignment_weight=.05 if cfg['consistency'] else 0.,class_selection='minimum select soft CE',test_read=False,
        consistency_scope='weak sample-level evidence-to-human-reason correspondence, not region/frame truth or causal grounding',
        shared_reason_gradient='classification features detached before reusing evidence head; reason loss updates shared heads/prefix and same decoder LoRA')
    save(out/'config.json',cfg);start=time.time()
    import platform,transformers,peft
    import transformers.models.mamba.modeling_mamba as mamba_impl
    save(out/'environment.json',{'torch':torch.__version__,'transformers':transformers.__version__,'peft':peft.__version__,
        'numpy':np.__version__,'bnb':bnb.__version__,'python':platform.python_version(),'hostname':platform.node(),
        'cuda':torch.version.cuda,'visible_gpus':os.getenv('CUDA_VISIBLE_DEVICES'),'gpu':torch.cuda.get_device_name(),
        'mamba_fast_path_available':getattr(mamba_impl,'is_fast_path_available',None)})
    save(out/'capacity.json',{'encoder':cfg['encoder'],'motion_trainable':count(heads.motion),'reference_GRU':52992,'matched_ratio':count(heads.motion)/52992,
        'motion_spec':heads.motion.spec,'heads_allocated_trainable':count(heads),'common_pool':'same learned attention pooling over all15 steps','frames':cfg['frames']})
    def cached(row):
        i=index[row['sample_key']];return cache['global'][i:i+1].cuda(),cache['sequence'][i:i+1].cuda()
    def forward(row,h,s):return heads(h,s,variant_motion(row,'normal'),inputs.indices)
    # Identical head warmup; only baseline input feature caches are reused.
    warm=torch.optim.AdamW(heads.parameters(),lr=3e-4,weight_decay=.01);order=list(groups['fit']);random.Random(seed).shuffle(order);warm.zero_grad(set_to_none=True)
    for i,row in enumerate(order[:16] if a.probe else order):
        logits,_,_=forward(row,*cached(row));q=torch.tensor([row['intent_distribution']],device='cuda')
        n=min(8,(16 if a.probe else len(order))-(i//8)*8);loss=-(q*logits.log_softmax(-1)).sum();(loss/n).backward()
        if (i+1)%8==0 or i+1==(16 if a.probe else len(order)):
            torch.nn.utils.clip_grad_norm_(heads.parameters(),1.);warm.step();warm.zero_grad(set_to_none=True)
    del warm
    torch.manual_seed(seed+5000);torch.cuda.manual_seed_all(seed+5000);model=add_lora(load_base(a.model).cuda())
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
    base=[p for p in model.parameters() if p.requires_grad]
    optim=bnb.optim.AdamW8bit([{'params':base,'lr':5e-5},{'params':list(heads.parameters()),'lr':3e-4}],weight_decay=.01)
    reasons={};bank=None;bank_index={};fit_items=[]
    if cfg['reason']:
        fit_items=read(root/'reason_fit.jsonl')
        for item in fit_items:reasons.setdefault(item['sample_key'],[]).append(item)
        bank=torch.load(root/'reason_bank.pt',map_location='cpu',weights_only=True);bank['vectors']=bank['vectors'].cuda();bank_index={k:i for i,k in enumerate(bank['ids'])}
    def representations(row):
        ins,_=inputs.pack(row);return inputs.representations(model,ins)
    def explain_loss(row,item,h,s):
        # Stop gradients into classification VLM activations, not shared evidence-head parameters.
        _,evidence,_=forward(row,h.detach(),s.detach());k=CLASSES.index(item['opinion']);value=evidence[:,k]
        packed,n=inputs.pack(row,opinion=item['opinion'],answer=inputs.answer(item));labels=packed.pop('labels')
        hook=evidence_hook(model,n-1,heads.prefix(value))
        try:output=original(model).model(**packed,use_cache=False).last_hidden_state
        finally:hook.remove()
        # Compute answer-token logits only, avoiding vocabulary logits for every image token.
        logits=original(model).lm_head(output[:,n-1:-1]);target=packed['input_ids'][:,n:]
        nll=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),target.reshape(-1))
        alignment=torch.zeros((),device='cuda')
        if cfg['consistency']:
            positive=bank_index[reason_id(item)];normalized=item['reason'].strip().lower()
            candidates=[j for j,x in enumerate(fit_items) if x['sample_key']!=item['sample_key'] and x['opinion']==item['opinion'] and x['reason'].strip().lower()!=normalized]
            rng=random.Random(seed+positive);negative=rng.sample(candidates,min(31,len(candidates)))
            ids=[positive]+[bank_index[reason_id(fit_items[j])] for j in negative]
            z=F.normalize(heads.reason_align(value),dim=-1);scores=z@bank['vectors'][ids].T/.07
            alignment=F.cross_entropy(scores,torch.zeros(1,dtype=torch.long,device='cuda'))
        return nll,alignment,int(target.numel())
    def predict(rs,tag):
        model.eval();heads.eval();records=[]
        with torch.inference_mode():
            for i,row in enumerate(rs):
                logits,_,_=forward(row,*representations(row));records.append(logits[0].float().cpu().numpy())
                if (i+1)%100==0:print(json.dumps({'stage':tag,'done':i+1,'total':len(rs)}),flush=True)
        return np.array(records)
    best=float('inf');best_epoch=None;history=[];reason_exposures=0
    for epoch in ([1] if a.probe else range(0,4)):
        if epoch:
            model.train();heads.train();optim.zero_grad(set_to_none=True);order=list(groups['fit']);random.Random(seed+epoch*100).shuffle(order)
            if a.probe:
                if cfg['reason']:order.sort(key=lambda r:r['sample_key'] not in reasons)
                order=order[:8]
            for i,row in enumerate(order):
                n=min(8,len(order)-(i//8)*8);h,s=representations(row);logits,_,_=forward(row,h,s)
                q=torch.tensor([row['intent_distribution']],device='cuda');loss=-(q*logits.float().log_softmax(-1)).sum();assert torch.isfinite(loss)
                # Keep detached features for shared evidence reason supervision after freeing classification graph.
                detached=(h.detach(),s.detach());(loss/n).backward();del h,s,logits
                reason_value=align_value=None
                if cfg['reason'] and row['sample_key'] in reasons:
                    items=reasons[row['sample_key']];item=items[(seed+epoch+i)%len(items)]
                    nll,align,_=explain_loss(row,item,*detached);reason_exposures+=1
                    assert torch.isfinite(nll+align);((.2*nll+(.05 if cfg['consistency'] else 0)*align)/n).backward()
                    reason_value=float(nll.detach());align_value=float(align.detach())
                    if not (out/'reason_gradient_audit.json').exists():
                        prefix_norm=math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in heads.prefix.parameters() if p.grad is not None))
                        align_norm=math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in heads.reason_align.parameters() if p.grad is not None))
                        assert prefix_norm>0
                        if cfg['consistency']:assert align_norm>0
                        save(out/'reason_gradient_audit.json',{'prefix_grad_norm':prefix_norm,'alignment_grad_norm':align_norm,'shared_head_updates':True,'classification_feature_stop_gradient':True})
                if i==0 and epoch==1:
                    motion_norm=math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in heads.motion.parameters() if p.grad is not None))
                    lora_norm=math.sqrt(sum(float(p.grad.detach().float().square().sum()) for p in base if p.grad is not None))
                    assert motion_norm>0 and lora_norm>0
                    assert not any(p.requires_grad for name,p in model.named_parameters() if 'lora_' not in name)
                    save(out/'gradient_audit.json',{'motion_grad_norm':motion_norm,'lora_grad_norm':lora_norm,'original_trainable':0,'lora_trainable':sum(p.numel() for p in base),'heads_trainable':count(heads)})
                if (i+1)%8==0 or i+1==len(order):
                    norm=torch.nn.utils.clip_grad_norm_(base+list(heads.parameters()),1.);assert torch.isfinite(norm);optim.step();optim.zero_grad(set_to_none=True)
                if (i+1)%50==0 or a.probe:
                    progress={'epoch':epoch,'sample':i+1,'total':len(order),'loss':float(loss.detach()),'reason_nll':reason_value,'weak_alignment':align_value,'seconds':time.time()-start}
                    save(out/'progress.json',progress);print(json.dumps(progress),flush=True)
            if a.probe:
                torch.save(heads.state_dict(),out/'best_heads.pt');model.save_pretrained(out/'best_adapter',safe_serialization=True)
                save(out/'calibration.json',{'temperature':1.,'threshold':.5,'fitted':False,'probe_only':True})
                save(out/'probe.json',{'peak_gib':torch.cuda.max_memory_allocated()/2**30,'config':cfg,'reason_exposures':reason_exposures});(out/'STATUS').write_text('COMPLETED');return
        z=predict(groups['select'],'select_'+str(epoch));q=[r['intent_distribution'] for r in groups['select']];m=metrics(q,softmax(z))
        history.append(dict(epoch=epoch,**m));save(out/'history.json',history)
        if m['vote_soft_ce']<best:
            best=m['vote_soft_ce'];best_epoch=epoch;torch.save(heads.state_dict(),out/'best_heads.pt');model.save_pretrained(out/'best_adapter',safe_serialization=True)
    del optim,base,model;gc.collect();torch.cuda.empty_cache()
    model=PeftModel.from_pretrained(load_base(a.model).cuda(),out/'best_adapter').eval();heads.load_state_dict(torch.load(out/'best_heads.pt',weights_only=True,map_location='cuda'));heads.eval()
    z=predict(groups['calibrate'],'calibrate');cal=calibrate(np.array([r['intent_distribution'] for r in groups['calibrate']]),z);cal['sample_keys']=[r['sample_key'] for r in groups['calibrate']];save(out/'calibration.json',cal)
    z=predict(groups['select'],'best_select');p0=softmax(z);p1=softmax(z/cal['temperature'])
    records=[{'sample_key':r['sample_key'],'video_id':r['video_id'],'target':r['intent_distribution'],'raw_logits':v.tolist(),'probabilities_uncalibrated':u.tolist(),'probabilities':p.tolist()} for r,v,u,p in zip(groups['select'],z,p0,p1)]
    (out/'select_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    result={'encoder':cfg['encoder'],'frames':cfg['frames'],'query':cfg['query'],'reason':cfg['reason'],'consistency':cfg['consistency'],'seed':seed,
        'best_epoch':best_epoch,'best_select':history[best_epoch],'select_raw_fixed':metrics(q,p0),'select_calibrated_fixed':metrics(q,p1),
        'select_calibrated_threshold':metrics(q,p1,cal['threshold']),'reason_exposures':reason_exposures,'wall_seconds':time.time()-start,
        'peak_gib':torch.cuda.max_memory_allocated()/2**30,'test_read':False}
    save(out/'metrics.json',result);(out/'STATUS').write_text('COMPLETED')

if __name__=='__main__':main()
