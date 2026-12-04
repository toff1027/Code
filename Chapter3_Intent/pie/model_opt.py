import hashlib,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image
from transformers import AutoProcessor
from peft import PeftModel
from legacy_model import BinaryHeads
from psi_core import load_base,original

class Inputs:
    def __init__(self,model,data):
        self.root=Path(data);self.proc=AutoProcessor.from_pretrained(model,local_files_only=True,size={'shortest_edge':32*28*28,'longest_edge':128*28*28});self.proc.tokenizer.padding_side='left'
    def message(self,row):
        content=[];images=[];memory=[];key=hashlib.sha256(row['sample_key'].encode()).hexdigest()[:16]
        for j,o in enumerate(row['full_observations']):
            observed={'position':j,'time':round((o['frame']-row['full_observations'][-1]['frame'])/30,4),'bbox':[round(v/d,4) for v,d in zip(o['bbox'],[row['width'],row['height']]*2)],'ego_speed_kmh':round(o['ego_speed_kmh'],3)}
            content.extend([{'type':'text','text':'Observed cues '+json.dumps(observed,separators=(',',':'))+'. Target crop, then red-box scene context.'},{'type':'image'},{'type':'image'}]);memory.append(observed)
            for view in ['target','context']:
                with Image.open(self.root/'views'/row['video_id']/(key+f'_{j}_{view}.jpg')) as im:images.append(im.convert('RGB'))
        content.append({'type':'text','text':'Using only these past 16 frames, predict whether the target pedestrian will initiate road crossing in the next 1 to 2 seconds. Classes: not_cross, cross. Historical memory: '+json.dumps(memory,separators=(',',':'))})
        return self.proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True),images
    def pack(self,rows):
        pairs=[self.message(r) for r in rows];texts=[p[0] for p in pairs];images=[im for p in pairs for im in p[1]]
        return {k:v.to('cuda') for k,v in self.proc(text=texts,images=images,padding=True,return_tensors='pt').items()}
    def features(self,model,ins):
        h=original(model).model(**ins,use_cache=False).last_hidden_state;image_id=original(model).config.image_token_id
        lengths=(ins['image_grid_thw'].prod(-1)//self.proc.image_processor.merge_size**2).tolist();assert len(lengths)==h.shape[0]*32
        merged=[];views=[]
        for b in range(h.shape[0]):
            positions=(ins['input_ids'][b]==image_id).nonzero().flatten();sizes=lengths[32*b:32*(b+1)];assert sum(sizes)==len(positions)
            parts=positions.split(sizes)
            merged.append(torch.stack([h[b,torch.cat(parts[2*j:2*j+2])].mean(0) for j in range(16)]))
            views.append(torch.stack([torch.stack([h[b,parts[2*j]].mean(0),h[b,parts[2*j+1]].mean(0)]) for j in range(16)]))
        return h[:,-1],torch.stack(merged),torch.stack(views)

def ego_values(row):
    o=row['full_observations'];speed=np.array([x['ego_speed_kmh']/3.6 for x in o],dtype=np.float32);dt=np.diff([x['frame'] for x in o])/30
    acc=np.r_[0,np.diff(speed)/dt];return np.stack([speed,acc],-1).astype(np.float32)
def numeric(rows,normalizer):
    motion=torch.tensor([r['motion_features'] for r in rows],dtype=torch.float32,device='cuda')
    ego=np.stack([ego_values(r) for r in rows]);ego=(ego-np.array(normalizer['mean']))/np.array(normalizer['std']);ego=np.clip(ego,-10,10)
    return motion,torch.tensor(ego,dtype=torch.float32,device='cuda')

class Heads(BinaryHeads):
    def __init__(self,cfg):
        super().__init__(cfg['seed']);self.cfg=cfg
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7000+cfg['seed'])
            if cfg['ego']:
                self.ego_encoder=nn.Sequential(nn.Linear(2,64),nn.GELU(),nn.Linear(64,256));self.ego_gate=nn.Parameter(torch.tensor(-2.))
            if cfg['split_views']:
                self.view_gate=nn.Linear(512,256);nn.init.zeros_(self.view_gate.weight);nn.init.zeros_(self.view_gate.bias)
            if cfg['trajectory']:
                self.future_head=nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Linear(128,8))
    def initialize(self,path):
        # Load only original shared modules from the PSI checkpoint. Added modules
        # retain deterministic initialization independent of which arms exist.
        baseline=BinaryHeads(self.cfg['seed']);baseline.transfer(path)
        info=self.load_state_dict(baseline.state_dict(),strict=False)
        expected=('ego_encoder.','ego_gate','view_gate.','future_head.')
        assert not info.unexpected_keys and all(k.startswith(expected) for k in info.missing_keys),info
    def forward(self,features,motion,ego):
        global_h,merged,views=features;seq=self.motion(motion.float())
        if self.cfg['split_views']:
            ped=self.visual(views[:,:,0].float());context=self.visual(views[:,:,1].float());gate=torch.sigmoid(self.view_gate(torch.cat([ped,context],-1)))
            visual=gate*ped+(1-gate)*context
        else:visual=self.visual(merged.float())
        memory=self.memory_proj(torch.cat([visual,seq],-1))
        if self.cfg['ego']:memory=memory+torch.sigmoid(self.ego_gate)*self.ego_encoder(ego.float())
        queries=self.queries.expand(memory.shape[0],-1,-1);value,_=self.attn(queries,memory,memory,need_weights=False);value=self.norm(value+queries)
        logits=self.classifier(value).diagonal(dim1=1,dim2=2)
        future=self.future_head(value.mean(1)).view(-1,2,4) if self.cfg['trajectory'] else None
        return logits,future

def initialize(model_path,psi,cfg,train=True):
    model=PeftModel.from_pretrained(load_base(model_path).cuda(),Path(psi)/'best_adapter',is_trainable=train)
    heads=Heads(cfg).cuda();heads.initialize(Path(psi)/'best_heads.pt')
    if train:model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});model.enable_input_require_grads()
    else:model.requires_grad_(False);heads.requires_grad_(False)
    return model,heads
