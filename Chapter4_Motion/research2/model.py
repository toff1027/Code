import torch
from torch import nn
import torch.nn.functional as F

def to_local(delta,angle):
    c,s=angle.cos(),angle.sin()
    return torch.stack([delta[...,0]*c+delta[...,1]*s,-delta[...,0]*s+delta[...,1]*c],-1)

def to_scene(delta,angle):
    c,s=angle.cos(),angle.sin()
    return torch.stack([delta[...,0]*c-delta[...,1]*s,delta[...,0]*s+delta[...,1]*c],-1)

class WorldModel(nn.Module):
    def __init__(self,codebook,continuous=False,joint=True,hidden=64):
        super().__init__();self.continuous=continuous;self.joint=joint;self.hidden=hidden
        self.register_buffer('codebook',codebook)
        self.encoder=nn.GRU(9,hidden,batch_first=True)
        self.intent=nn.Linear(6,hidden,bias=False);self.gate=nn.Linear(hidden,hidden)
        self.state=nn.Linear(4,hidden);self.attn=nn.MultiheadAttention(hidden,4,batch_first=True)
        self.token_emb=nn.Embedding(len(codebook)+1,16);self.bos=len(codebook)
        self.decoder=nn.GRUCell(hidden*2+4+32,hidden)
        self.out=nn.Linear(hidden,2 if continuous else len(codebook))
    def encode(self,b,intent):
        B,N,T,D=b['hist'].shape
        _,h=self.encoder(b['hist'].reshape(B*N,T,D));h=h[0].reshape(B,N,-1)
        return h+torch.sigmoid(self.gate(h))*self.intent(intent)
    def condition(self,h,p,v,mask):
        x=h+self.state(torch.cat([p/20,v/10],-1))
        if not self.joint:return torch.zeros_like(x)
        a,_=self.attn(x,x,x,key_padding_mask=~mask,need_weights=False)
        return a
    def teacher_loss(self,b,intent):
        B,N=b['agents'].shape;h0=self.encode(b,intent);h=h0.clone();p=b['p0'];v=b['v0'];prev=torch.full((B,N),self.bos,device=p.device,dtype=torch.long)
        lastvalid=b['agents'];total=p.sum()*0;denom=p.sum()*0
        for t in range(b['future'].shape[1]):
            delta=b['future'][:,t]-p;local=to_local(delta,b['angle'])
            labels=torch.cdist(local,self.codebook).argmin(-1)
            token=self.token_emb(labels)*b['agents'][...,None]
            counts=b['agents'].cumsum(1).clamp_min(1)[...,None]
            intra=(token.cumsum(1)-token)/(counts-1).clamp_min(1)
            if not self.joint or self.continuous:intra=torch.zeros_like(intra)
            ctx=self.condition(h,p,v,b['agents'])
            inp=torch.cat([h0,ctx,p/20,v/10,self.token_emb(prev),intra],-1)
            h=self.decoder(inp.reshape(B*N,-1),h.reshape(B*N,-1)).reshape(B,N,-1)
            logits=self.out(h);valid=b['valid'][:,t]&lastvalid
            if self.continuous:
                pred=to_local(b['v0']*.5,b['angle'])+logits
                loss=F.smooth_l1_loss(pred,local,reduction='none').sum(-1)
            else:
                pred=logits.softmax(-1)@self.codebook
                loss=F.cross_entropy(logits.transpose(1,2),labels,reduction='none')+.2*F.smooth_l1_loss(pred,local,reduction='none').sum(-1)
            total=total+(loss*valid).sum();denom=denom+valid.sum()
            nextp=torch.where(b['valid'][:,t,:,None],b['future'][:,t],p)
            v=(nextp-p)/.5;p=nextp;prev=torch.where(valid,labels,prev);lastvalid=b['valid'][:,t]
        return total/denom.clamp_min(1)
    @torch.no_grad()
    def rollout(self,b,intent,k=6):
        B,N=b['agents'].shape
        if self.continuous:k=1
        bb={key:(val.repeat_interleave(k,0) if torch.is_tensor(val) else val) for key,val in b.items() if key not in ['future','valid','label']}
        intent=intent.repeat_interleave(k,0);M=B*k;h0=self.encode(bb,intent);h=h0.clone();p=bb['p0'];v=bb['v0'];mask=bb['agents'];prev=torch.full((M,N),self.bos,device=p.device,dtype=torch.long)
        result=[];logps=torch.zeros(M,device=p.device)
        for t in range(12):
            ctx=self.condition(h,p,v,mask);states=[];deltas=[];nexttok=[];token_sum=torch.zeros((M,16),device=p.device);cnt=torch.zeros((M,1),device=p.device)
            for i in range(N):
                intra=token_sum/cnt.clamp_min(1)
                if not self.joint or self.continuous:intra=torch.zeros_like(intra)
                inp=torch.cat([h0[:,i],ctx[:,i],p[:,i]/20,v[:,i]/10,self.token_emb(prev[:,i]),intra],-1)
                hi=self.decoder(inp,h[:,i]);logits=self.out(hi);states.append(hi)
                if self.continuous:
                    d=to_local(bb['v0'][:,i]*.5,bb['angle'][:,i])+logits;tok=torch.cdist(d[:,None],self.codebook).argmin(-1)[:,0]
                else:
                    prob=logits.softmax(-1);sampled=torch.multinomial(prob,1)[:,0];greedy=prob.argmax(-1)
                    # Every scene includes one greedy mode and k-1 ancestral samples. They are not calibrated mixture weights.
                    tok=torch.where(torch.arange(M,device=p.device)%k==0,greedy,sampled)
                    d=self.codebook[tok];logps+=prob.gather(1,tok[:,None])[:,0].clamp_min(1e-9).log()*mask[:,i]
                deltas.append(to_scene(d,bb['angle'][:,i]));nexttok.append(tok)
                token_sum+=self.token_emb(tok)*mask[:,i,None];cnt+=mask[:,i,None]
            h=torch.stack(states,1);delta=torch.stack(deltas,1)*mask[...,None];p=p+delta;v=delta/.5;prev=torch.stack(nexttok,1);result.append(p)
        xy=torch.stack(result,1).reshape(B,k,12,N,2)
        return xy,logps.reshape(B,k)
