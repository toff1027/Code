import json,hashlib
from pathlib import Path
import torch
from torch import nn
from PIL import Image
from transformers import AutoProcessor
from psi_core import Heads,load_base,add_lora,original,count

class BinaryHeads(Heads):
    def __init__(self,seed):
        super().__init__('mamba','three',seed=seed,explain=False)
        self.queries=nn.Parameter(self.queries.detach()[:,[0,2]].clone())
        self.classifier[-1]=nn.Linear(128,2)
    def transfer(self,path):
        state=torch.load(path,map_location='cpu',weights_only=True)
        state['queries']=state['queries'][:,[0,2]].clone()
        for key in ['classifier.4.weight','classifier.4.bias']:state[key]=state[key][[0,2]].clone()
        ignored=[k for k in state if k.startswith(('prefix.','reason_align.'))]
        for key in ignored:state.pop(key)
        self.load_state_dict(state,strict=True);return ignored

class Inputs:
    def __init__(self,model,root):
        self.root=Path(root);self.indices=list(range(16));self.proc=AutoProcessor.from_pretrained(model,local_files_only=True,size={'shortest_edge':32*28*28,'longest_edge':128*28*28})
    def pack(self,row):
        content=[];images=[];memory=[];key=hashlib.sha256(row['sample_key'].encode()).hexdigest()[:16]
        for j,o in enumerate(row['full_observations']):
            observed={'position':j,'time':round((o['frame']-row['full_observations'][-1]['frame'])/30,4),'bbox':[round(v/d,4) for v,d in zip(o['bbox'],[row['width'],row['height']]*2)],'ego_speed_kmh':round(o['ego_speed_kmh'],3)}
            # These cues precede their images, so causal image-token states can
            # actually attend to speed/time/box inputs used by the query head.
            content.extend([{'type':'text','text':'Observed cues '+json.dumps(observed,separators=(',',':'))+'. Target crop, then red-box scene context.'},{'type':'image'},{'type':'image'}])
            for view in ['target','context']:
                with Image.open(self.root/'views'/row['video_id']/(key+f'_{j}_{view}.jpg')) as im:images.append(im.convert('RGB'))
            memory.append(observed)
        content.append({'type':'text','text':'Using only these past 16 frames, predict whether the target pedestrian will initiate road crossing in the next 1 to 2 seconds. Classes: not_cross, cross. Historical memory: '+json.dumps(memory,separators=(',',':'))})
        text=self.proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        return {k:v.to('cuda') for k,v in self.proc(text=[text],images=images,return_tensors='pt').items()}
    def representations(self,model,ins):
        hidden=original(model).model(**ins,use_cache=False).last_hidden_state
        positions=(ins['input_ids'][0]==original(model).config.image_token_id).nonzero().flatten()
        lengths=(ins['image_grid_thw'].prod(-1)//(self.proc.image_processor.merge_size**2)).tolist()
        assert len(lengths)==32 and sum(lengths)==len(positions)
        parts=positions.split(lengths)
        seq=torch.stack([hidden[:,torch.cat(parts[2*j:2*j+2]),:].mean(1) for j in range(16)],1)
        return hidden[:,-1],seq

def motion(row):return torch.tensor([row['motion_features']],device='cuda',dtype=torch.float32)
