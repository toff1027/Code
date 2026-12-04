"""Matched motion encoders; timestamped image evidence; shared evidence explanation."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from PIL import Image,ImageDraw,ImageOps
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,MambaConfig,MambaModel
from peft import LoraConfig,TaskType,get_peft_model,PeftModel

CLASSES=['not_cross','not_sure','cross']
TARGETS=r'model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'

def load_base(path):
    m=Qwen3VLForConditionalGeneration.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    m.config.use_cache=False;return m

def original(m):return m.get_base_model() if isinstance(m,PeftModel) else m

def add_lora(m):return get_peft_model(m,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,bias='none',target_modules=TARGETS,task_type=TaskType.CAUSAL_LM))

def count(m):return sum(p.numel() for p in m.parameters() if p.requires_grad)

class Temporal(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        if kind=='gru':self.net=nn.GRU(8,128,batch_first=True);self.spec={'hidden':128,'layers':1}
        elif kind=='transformer':
            self.input=nn.Linear(8,64);self.pos=nn.Parameter(torch.zeros(1,15,64));nn.init.normal_(self.pos,std=.02)
            layer=nn.TransformerEncoderLayer(64,4,48,dropout=.1,batch_first=True,norm_first=True)
            self.net=nn.TransformerEncoder(layer,2,enable_nested_tensor=False);self.output=nn.Linear(64,128)
            self.spec={'hidden':64,'layers':2,'heads':4,'ffn':48,'position':'learned 15 historical positions'}
        elif kind=='mamba':
            # Real HF selective SSM with its own initialization, not an RNN approximation.
            # Width selected ONLY by trainable parameter count, never by data or scores.
            candidates=[]
            for width in range(48,97,8):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(990)
                    cfg=MambaConfig(vocab_size=1,hidden_size=width,state_size=16,num_hidden_layers=1,expand=2,conv_kernel=4,use_cache=False)
                    model=MambaModel(cfg);model.embeddings.requires_grad_(False)
                    total=count(model)+8*width+width+width*128+128
                    candidates.append((abs(total-52992),width,total))
            _,width,total=min(candidates)
            self.input=nn.Linear(8,width)
            cfg=MambaConfig(vocab_size=1,hidden_size=width,state_size=16,num_hidden_layers=1,expand=2,conv_kernel=4,use_cache=False)
            self.net=MambaModel(cfg);self.net.embeddings.requires_grad_(False);self.output=nn.Linear(width,128)
            self.spec={'implementation':'transformers.MambaModel 4.57.1','hidden':width,'layers':1,'state':16,'expand':2,'conv':4,'backend':'official torch fallback if CUDA extensions unavailable'}
        else:raise ValueError(kind)
        assert .90<=count(self)/52992<=1.10,(kind,count(self))

    def forward(self,x):
        if self.kind=='gru':return self.net(x)[0]
        if self.kind=='transformer':return self.output(self.net(self.input(x)+self.pos))
        return self.output(self.net(inputs_embeds=self.input(x),use_cache=False).last_hidden_state)

class Heads(nn.Module):
    def __init__(self,kind,query,hidden=2560,seed=17,explain=False):
        super().__init__();self.query_mode=query
        # Common modules initialized identically despite encoder-specific RNG consumption.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed+1000)
            self.visual=nn.Sequential(nn.LayerNorm(hidden),nn.Linear(hidden,256),nn.GELU())
            self.classifier=nn.Sequential(nn.LayerNorm(256),nn.Linear(256,128),nn.GELU(),nn.Dropout(.1),nn.Linear(128,3))
            self.motion_proj=nn.Sequential(nn.Linear(128,256),nn.GELU());self.gate=nn.Linear(512,256)
            self.pool=nn.Linear(128,1)
        with torch.random.fork_rng(devices=[]):torch.manual_seed(seed+2000);self.motion=Temporal(kind)
        if query!='gate':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+3000)
                self.memory_proj=nn.Sequential(nn.Linear(384,256),nn.GELU(),nn.LayerNorm(256))
                self.attn=nn.MultiheadAttention(256,4,dropout=.1,batch_first=True)
                self.queries=nn.Parameter(torch.randn(1,1 if query=='shared' else 3,256)*.02)
                self.norm=nn.LayerNorm(256)
        # Both explanation ablations have identical prefix/alignment parameter capacity.
        if explain:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed+4000)
                self.prefix=nn.Linear(256,hidden);self.reason_align=nn.Linear(256,256)

    def forward(self,global_h,visual_seq,motion,indices):
        seq=self.motion(motion.float());pool=(self.pool(seq).softmax(1)*seq).sum(1)
        v=self.visual(global_h.float());m=self.motion_proj(pool)
        if self.query_mode=='gate':
            gate=torch.sigmoid(self.gate(torch.cat([v,m],-1)));f=gate*v+(1-gate)*m
            return self.classifier(f),f[:,None,:].expand(-1,3,-1),None
        mem=self.memory_proj(torch.cat([self.visual(visual_seq.float()),seq[:,indices,:]],-1))
        q=self.queries.expand(mem.shape[0],-1,-1)
        value,weights=self.attn(q,mem,mem,need_weights=True)
        value=self.norm(value+q)
        if self.query_mode=='shared':value=value.expand(-1,3,-1)
        all_logits=self.classifier(value);logits=all_logits.diagonal(dim1=1,dim2=2)
        return logits,value,weights

def sampled(k):return np.rint(np.linspace(0,14,k)).astype(int).tolist()

def variant_motion(row,variant):
    x=np.array(row['motion_features'],dtype=np.float32).copy()
    if variant in ['reverse_all','reverse_motion']:
        base=x[::-1,:4].copy();x[:,:4]=base;x[:,4:]=np.vstack([np.zeros((1,4)),30*np.diff(base,axis=0)])
    elif variant in ['repeat_all','repeat_motion']:x[:,:4]=x[-1,:4];x[:,4:]=0
    elif variant=='zero_motion':x[:]=0
    return torch.tensor(x[None],device='cuda')

class Inputs:
    def __init__(self,model,data,k):
        self.root=Path(data);self.k=k;self.indices=sampled(k)
        self.proc=AutoProcessor.from_pretrained(model,local_files_only=True,size={'shortest_edge':32*28*28,'longest_edge':128*28*28})

    def frames(self,row,variant):
        ids=self.indices.copy()
        if variant in ['reverse_all','reverse_visual']:ids=ids[::-1]
        if variant in ['repeat_all','repeat_visual']:ids=[14]*self.k
        return ids

    def pack(self,row,variant='normal',opinion=None,answer=None):
        indices=self.frames(row,variant);images=[];content=[];memory=[]
        boxes=[o['bbox'] for o in row['full_observations']]
        for slot,j in enumerate(indices):
            o=row['full_observations'][j];key=hashlib.sha256(row['sample_key'].encode()).hexdigest()[:16]
            # Views are individually cached at identical resolution for every frame-count arm.
            for view in ['target','context']:
                with Image.open(self.root/'views'/row['video_id']/(key+f'_{j}_{view}.jpg')) as im:images.append(im.convert('RGB'))
            content.extend([{'type':'text','text':f'Historical position {slot}: target crop, then red-box context.'},{'type':'image'},{'type':'image'}])
            memory.append({'position':slot,'time':round((self.indices[slot]-14)/30,4),'box':[round(v/d,4) for v,d in zip(boxes[j],[row['width'],row['height']]*2)]})
        query=('Use only the historical observations to estimate current driver interpretations: not_cross, not_sure, cross. '
               'not_sure is a distinct human opinion. Memory: '+json.dumps(memory,separators=(',',':')))
        if opinion is not None:
            query+=' Given opinion '+opinion+', explain visible historical cues. Return exactly one JSON with string fields opinion and reason. Shared evidence follows: '
        content.append({'type':'text','text':query})
        prefix=self.proc.apply_chat_template([{'role':'user','content':content}],tokenize=False,add_generation_prompt=True)
        ins=self.proc(text=[prefix],images=images,return_tensors='pt')
        prefix_len=ins['input_ids'].shape[1]
        if answer is not None:
            tail=torch.tensor([self.proc.tokenizer.encode(answer+self.proc.tokenizer.eos_token,add_special_tokens=False)])
            ins['input_ids']=torch.cat([ins['input_ids'],tail],1);ins['attention_mask']=torch.cat([ins['attention_mask'],torch.ones_like(tail)],1)
            labels=ins['input_ids'].clone();labels[:,:prefix_len]=-100;ins['labels']=labels
        ins={key:value.to('cuda') for key,value in ins.items()}
        return ins,prefix_len

    def representations(self,model,ins):
        h=original(model).model(**ins,use_cache=False).last_hidden_state
        image_id=original(model).config.image_token_id;positions=(ins['input_ids'][0]==image_id).nonzero().flatten()
        lengths=(ins['image_grid_thw'].prod(-1)//(self.proc.image_processor.merge_size**2)).tolist()
        assert sum(lengths)==len(positions) and len(lengths)==2*self.k
        pieces=positions.split(lengths);seq=[]
        for i in range(self.k):seq.append(h[:,torch.cat(pieces[i*2:i*2+2]),:].mean(1))
        return h[:,-1],torch.stack(seq,1)

    def answer(self,item):
        text=self.proc.tokenizer.decode(self.proc.tokenizer.encode(item['reason'],add_special_tokens=False)[:192])
        return json.dumps({'opinion':item['opinion'],'reason':text},ensure_ascii=False,separators=(',',':'))

def evidence_hook(model,position,prefix):
    # Inject shared learned evidence at a text-prefix position; never into image placeholders.
    def hook(module,args,value):
        if value.shape[1]<=position:return value
        result=value.clone();result[:,position,:]=result[:,position,:]+prefix.to(result.dtype)
        return result
    return original(model).get_input_embeddings().register_forward_hook(hook)
