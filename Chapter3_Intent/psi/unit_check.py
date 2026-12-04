import argparse,json,torch
from core import Temporal,Heads,count
from protocol import save

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();torch.set_num_threads(2);records={}
    common=None
    for kind in ['gru','transformer','mamba']:
        h=Heads(kind,'gate');x=torch.randn(2,15,8);seq=h.motion(x);assert seq.shape==(2,15,128)
        loss=seq.square().mean();loss.backward();norm=sum(float(p.grad.abs().sum()) for p in h.motion.parameters() if p.grad is not None)
        assert torch.isfinite(seq).all() and norm>0
        shared={k:v.detach().clone() for k,v in h.state_dict().items() if k.startswith(('visual.','classifier.','motion_proj.','gate.','pool.'))}
        if common is None:common=shared
        else:assert all(torch.equal(v,common[k]) for k,v in shared.items())
        h.eval();assert float((h.motion(x)-h.motion(x.flip(1))).abs().max())>1e-7
        records[kind]={'parameters':count(h.motion),'ratio':count(h.motion)/52992,'spec':h.motion.spec,'shape':list(seq.shape),'finite_backward':True,'common_weights_identical':True}
    for query in ['shared','three']:
        h=Heads('gru',query,hidden=2560,explain=True);logits,evidence,weights=h(torch.randn(1,2560),torch.randn(1,4,2560),torch.randn(1,15,8),[0,5,9,14]);assert logits.shape==(1,3) and evidence.shape==(1,3,256)
        (logits.sum()+h.prefix(evidence[:,0]).square().mean()).backward();assert h.prefix.weight.grad is not None
    save(a.out,records);print(json.dumps(records,indent=2))

if __name__=='__main__':main()
