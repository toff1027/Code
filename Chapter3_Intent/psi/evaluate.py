"""Read-only tests, temporal interventions and explicit explanation audit limits."""
import argparse,csv,hashlib,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from peft import PeftModel
from core import Heads,Inputs,load_base,original,variant_motion,evidence_hook,CLASSES
from protocol import read,save,metrics,softmax

VARIANTS=['normal','reverse_all','repeat_all','zero_motion','reverse_motion','repeat_motion','reverse_visual','repeat_visual']

def main():
    p=argparse.ArgumentParser()
    for n in ['root','model','run','out']:p.add_argument('--'+n,required=True)
    p.add_argument('--action',choices=['test','diagnostics','explanations'],required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    root=Path(a.root);run=Path(a.run);out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'STATUS').write_text('RUNNING')
    try:execute(a,root,run,out)
    except Exception:
        (out/'STATUS').write_text('FAILED');(out/'error.txt').write_text(traceback.format_exc());raise

def execute(a,root,run,out):
    cfg=json.loads((run/'config.json').read_text());cal=json.loads((run/'calibration.json').read_text());torch.set_num_threads(3)
    inputs=Inputs(a.model,root,cfg['frames']);model=PeftModel.from_pretrained(load_base(a.model).cuda(),run/'best_adapter').eval()
    heads=Heads(cfg['encoder'],cfg['query'],original(model).config.text_config.hidden_size,cfg['seed'],cfg['reason']).cuda()
    heads.load_state_dict(torch.load(run/'best_heads.pt',map_location='cuda',weights_only=True));heads.eval()
    model.requires_grad_(False);heads.requires_grad_(False)
    files=[run/'best_heads.pt',run/'calibration.json']+list((run/'best_adapter').glob('*.safetensors'))
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();fingerprints={str(f):sha(f) for f in files};start=time.time()
    if a.action=='test':
        assert (root/'TEST_PROTOCOL_LOCK.json').exists(),'All model choices must be frozen before test'
        rows=read(root/'test_manifest.jsonl');assert len(rows)==1517 and all(r['role']=='test' for r in rows)
    else:
        rows=sorted([r for r in read(root/'manifest.jsonl') if r['role']=='select'],key=lambda r:hashlib.sha256(('suite-diagnostics/'+r['sample_key']).encode()).hexdigest())
        rows=rows[:(48 if a.action=='explanations' else 192)]
    if a.smoke:
        assert a.action!='test';rows=rows[:(1 if a.action=='explanations' else 2)]
    def forward(row,variant):
        packed,_=inputs.pack(row,variant);h,s=inputs.representations(model,packed)
        logits,evidence,attn=heads(h,s,variant_motion(row,variant),inputs.indices)
        return logits[0].float().cpu().numpy(),evidence,attn,packed['input_ids'].shape[1]
    if a.action=='explanations':
        assert cfg['reason'];records=[];valid=nonempty=consistent=0
        for i,row in enumerate(rows):
            with torch.inference_mode():_,evidence,attn,_=forward(row,'normal')
            for k,opinion in enumerate(CLASSES):
                packed,n=inputs.pack(row,opinion=opinion);prefix=heads.prefix(evidence[:,k]);hook=evidence_hook(model,n-1,prefix)
                try:
                    with torch.inference_mode():answer=model.generate(**packed,do_sample=False,max_new_tokens=320,use_cache=True)
                finally:hook.remove()
                text=inputs.proc.tokenizer.decode(answer[0,n:],skip_special_tokens=True)
                item={'sample_key':row['sample_key'],'given_opinion':opinion,'raw_output':text,'human_factual_accuracy':None,
                    'attention_weights':None if attn is None else attn[0].detach().cpu().tolist()}
                try:
                    obj=json.loads(text.strip());good=isinstance(obj,dict) and set(obj)=={'opinion','reason'} and all(isinstance(obj[k],str) for k in obj)
                    valid+=int(good);nonempty+=int(good and bool(obj['reason'].strip()));consistent+=int(good and obj['opinion']==opinion);item['schema_valid']=good
                except (ValueError,TypeError):item['schema_valid']=False
                records.append(item)
            if (i+1)%4==0:print('explained',i+1,len(rows),flush=True)
            (out/'explanations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        # Human target reasons are used only here as held-out SELECT supervision for NLL,
        # never as classification inputs or invented grounding truth.
        lookup={r['sample_key']:r for r in read(root/'manifest.jsonl')}
        targets=sorted(read(root/'reason_select.jsonl'),key=lambda r:hashlib.sha256((r['sample_key']+r['reason']).encode()).hexdigest())[:96]
        if a.smoke:targets=targets[:2]
        losses={'shared_prefix':[],'zero_prefix':[]}
        for item in targets:
            row=lookup[item['sample_key']]
            with torch.inference_mode():_,evidence,_,_=forward(row,'normal')
            for mode in losses:
                packed,n=inputs.pack(row,opinion=item['opinion'],answer=inputs.answer(item));packed.pop('labels');value=heads.prefix(evidence[:,CLASSES.index(item['opinion'])])
                if mode=='zero_prefix':value=value*0
                hook=evidence_hook(model,n-1,value)
                try:
                    with torch.inference_mode():
                        h=original(model).model(**packed,use_cache=False).last_hidden_state
                        logits=original(model).lm_head(h[:,n-1:-1]);target=packed['input_ids'][:,n:]
                        losses[mode].append((float(F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),target.reshape(-1))),target.numel()))
                finally:hook.remove()
        nll={key:sum(x*n for x,n in values)/sum(n for _,n in values) for key,values in losses.items()}
        with (out/'人工证据核验模板.csv').open('w',newline='') as f:
            fields=['sample_key','given_opinion','raw_output','visible_facts_correct','opinion_supported','supporting_frames_or_regions','contradictions','reviewer_notes']
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for r in records:w.writerow({k:r.get(k,'') for k in fields})
        result={'generated':len(records),'strict_schema_valid':valid,'nonempty_reason':nonempty,'opinion_consistent':consistent,
            'reason_select_pairs':len(targets),'teacher_forced_reason_nll':nll,'human_factual_accuracy':None,
            'evidence_consistency_scope':'weak observation-human rationale matching; no region/frame labels. Attention and prefix sensitivity do not prove factual truth.'}
    else:
        variants=['normal'] if a.action=='test' else VARIANTS;records={v:[] for v in variants};tokens=[]
        with torch.inference_mode():
            for i,row in enumerate(rows):
                for variant in variants:
                    z,_,_,n=forward(row,variant);p0=softmax(z);p1=softmax(z/cal['temperature']);tokens.append(n)
                    records[variant].append({'sample_key':row['sample_key'],'video_id':row['video_id'],'target':row['intent_distribution'],
                        'raw_logits':z.tolist(),'probabilities_uncalibrated':p0.tolist(),'probabilities':p1.tolist()})
                if (i+1)%25==0:print(a.action,i+1,len(rows),time.time()-start,flush=True)
        fit=[r for r in read(root/'manifest.jsonl') if r['role']=='fit'];fq=np.array([r['intent_distribution'] for r in fit]);entropy=lambda q:-(q*np.log(np.clip(q,1e-8,1))).sum(-1)
        lo,hi=np.quantile(entropy(fq),[1/3,2/3]);result={'variants':{},'entropy_cutoffs_fit_only':[float(lo),float(hi)],'tokens_mean':sum(tokens)/len(tokens)}
        for variant,rs in records.items():
            (out/(variant+'_predictions.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rs))
            q=np.array([r['target'] for r in rs]);p0=np.array([r['probabilities_uncalibrated'] for r in rs]);p1=np.array([r['probabilities'] for r in rs]);e=entropy(q)
            result['variants'][variant]={'raw_fixed':metrics(q,p0),'calibrated_fixed':metrics(q,p1),'calibrated_threshold':metrics(q,p1,cal['threshold']),'disagreement_groups':{}}
            for name,mask in [('low',e<=lo),('medium',(e>lo)&(e<=hi)),('high',e>hi),('not_sure_majority',q[:,1]>=.5)]:
                if mask.any():result['variants'][variant]['disagreement_groups'][name]={'n':int(mask.sum()),'raw_fixed':metrics(q[mask],p0[mask]),'calibrated_threshold':metrics(q[mask],p1[mask],cal['threshold'])}
            if variant!='normal':
                base=np.array([r['probabilities'] for r in records['normal']]);mix=(base+p1)/2
                js=.5*((base*np.log(np.clip(base/mix,1e-8,None))).sum(-1)+(p1*np.log(np.clip(p1/mix,1e-8,None))).sum(-1))
                result['variants'][variant]['intervention_change']={'mean_JS':float(js.mean()),'binary_flip_rate':float(((base@[0.,.5,1.]>=cal['threshold'])!=(p1@[0.,.5,1.]>=cal['threshold'])).mean()),
                    'note':'perturbed inputs are diagnostics, not annotated counterfactual truths; zero_motion removes dedicated branch only, visual/text memory still carries motion cues'}
    result.update(config=cfg,action=a.action,seconds=time.time()-start,checkpoint_files_unchanged=all(sha(Path(f))==v for f,v in fingerprints.items()))
    assert result['checkpoint_files_unchanged'];save(out/'metrics.json',result);(out/'STATUS').write_text('COMPLETED')

if __name__=='__main__':main()
