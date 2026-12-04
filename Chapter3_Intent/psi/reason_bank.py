import argparse,hashlib,json,time
from pathlib import Path
import torch
from core import load_base,Inputs
from protocol import read,save

def reason_id(x):return x['sample_key']+'|'+str(x['annotator'])+'|'+str(x['annotation_frame'])+'|'+x['opinion']

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--model',required=True);a=p.parse_args();root=Path(a.root)
    torch.set_num_threads(3);model=load_base(a.model).cuda().eval();model.requires_grad_(False);proc=Inputs(a.model,root,4).proc
    generator=torch.Generator().manual_seed(20261026);project=torch.randn(model.config.text_config.hidden_size,256,generator=generator)/model.config.text_config.hidden_size**.5;project=project.cuda()
    items=read(root/'reason_fit.jsonl')+read(root/'reason_select.jsonl');vectors=[];start=time.time()
    with torch.inference_mode():
        for i,item in enumerate(items):
            text=proc.apply_chat_template([{'role':'user','content':'Represent these historical traffic observations: '+item['reason']}],tokenize=False,add_generation_prompt=True)
            ins={k:v.cuda() for k,v in proc.tokenizer(text,return_tensors='pt').items()}
            h=model.model(**ins,use_cache=False).last_hidden_state[0,-1].float();vectors.append(torch.nn.functional.normalize(h@project,dim=-1).cpu())
            if (i+1)%100==0:print(i+1,len(items),time.time()-start,flush=True)
    torch.save({'ids':[reason_id(i) for i in items],'vectors':torch.stack(vectors),'fit_count':len(read(root/'reason_fit.jsonl')),'representation':'frozen base Qwen text contextual last hidden; fixed random projection to256'},root/'reason_bank.pt')
    save(root/'reason_bank_audit.json',{'pairs':len(items),'seconds':time.time()-start,'test_or_calibration_reasons':False,'frozen_target_encoder':True,'uses_human_train_and_select_reasons_only':True})
    (root/'REASON_BANK_STATUS').write_text('COMPLETED')

if __name__=='__main__':main()
