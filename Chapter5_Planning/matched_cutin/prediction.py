"""Small supervised two-mode forecasts. No scenario labels or future states at inference."""
import numpy as np
from dataset import TIMES,wrap

RIDGES=(.01,.1,1.,10.,100.)


def standardized(x):
    return np.mean(x,axis=0),np.maximum(np.std(x,axis=0),.05)


def design(x,mu,scale):
    xx=np.clip((x-mu)/scale,-6.,6.)
    return np.column_stack([np.ones(len(xx)),xx])


def fit_ridge(x,y,lam):
    mu,scale=standardized(x);d=design(x,mu,scale)
    reg=np.diag(np.r_[0.,np.full(d.shape[1]-1,lam)])
    w=np.linalg.solve(d.T@d+reg,d.T@y)
    return dict(mu=mu,scale=scale,w=w)


def apply(head,x):
    return design(x,head['mu'],head['scale'])@head['w']


def fit_gate(rows,lam):
    x=np.stack([r['lateral'] for r in rows]);y=np.array([r['mode'] for r in rows])
    mu,scale=standardized(x);d=design(x,mu,scale)
    reg=np.diag(np.r_[0.,np.full(d.shape[1]-1,lam)])
    w=np.zeros(d.shape[1])
    for _ in range(40):
        p=1/(1+np.exp(-np.clip(d@w,-40,40)))
        g=d.T@(p-y)+reg@w
        h=d.T@((p*(1-p))[:,None]*d)+reg+np.eye(len(w))*1e-9
        update=np.linalg.solve(h,g);w-=update
        if np.max(np.abs(update))<1e-8:break
    return dict(mu=mu,scale=scale,w=w)


def probability(gate,row):
    return float(1/(1+np.exp(-np.clip(apply(gate,row['lateral'][None])[0],-40,40))))


def targets(row,kind):
    if kind=='xy':
        nominal=row['pos']+TIMES[:,None]*row['velocity']
        return (row['true_xy']-nominal).reshape(3,10)
    delta=wrap(row['true_yaw']-row['angle'])
    return np.concatenate([np.sin(delta),np.cos(delta)-1],axis=1)


def forecast(head,row,kind):
    value=apply(head,row['x'])
    if kind=='xy':
        return row['pos']+TIMES[:,None]*row['velocity']+value.reshape(3,5,2)
    return row['angle']+np.arctan2(value[:,:5],1+value[:,5:])


def tune(train,val):
    def gate_loss(lam):
        g=fit_gate(train,lam)
        return float(np.mean([-np.log(max(1e-12,probability(g,r) if r['mode'] else 1-probability(g,r))) for r in val]))
    chosen={'gate':min(RIDGES,key=gate_loss)}
    model={'gate':fit_gate(train,chosen['gate'])}
    for kind in ('xy','yaw'):
        def train_heads(lam):
            heads=[]
            for mode in (0,1):
                subset=[r for r in train if r['mode']==mode]
                heads.append(fit_ridge(np.concatenate([r['x'] for r in subset]),np.concatenate([targets(r,kind) for r in subset]),lam))
            return heads
        def loss(lam):
            heads=train_heads(lam);errors=[]
            for r in val:
                output=forecast(heads[r['mode']],r,kind)
                err=np.linalg.norm(output-r['true_xy'],axis=-1) if kind=='xy' else np.abs(wrap(output-r['true_yaw']))
                errors.append(err.mean())
            return np.mean(errors)
        chosen[kind]=min(RIDGES,key=loss)
        model[kind]=train_heads(chosen[kind])
    return model,chosen


def predict(model,r):
    p=probability(model['gate'],r)
    xy=np.stack([forecast(head,r,'xy') for head in model['xy']],axis=1)
    learned=np.stack([forecast(head,r,'yaw') for head in model['yaw']],axis=1)
    hist=np.broadcast_to(r['angle']+TIMES*r['rate'],learned.shape)
    diff=np.diff(xy,axis=2,prepend=np.broadcast_to(r['pos'],(3,2,1,2)))
    tangent=np.arctan2(diff[...,1],diff[...,0])
    for i in range(5):
        tangent[:,:,i]=np.where(np.linalg.norm(diff[:,:,i],axis=-1)<.10,r['angle'] if i==0 else tangent[:,:,i-1],tangent[:,:,i])
    return xy,[1-p,p],dict(historical=hist,tangent=tangent,supervised=learned)
