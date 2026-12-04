"""Calibrate only after architecture lock, then evaluate the sealed test split."""
import argparse,json,time,traceback
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from model_opt import Inputs,initialize,numeric
from train_opt import restore
from protocol import read,save,sha,metrics,probabilities,batches

FOLD0={'set05_video_0001','set06_video_0004'}
def fit(kind,d,y):
    if kind=='identity':return {'a':1.,'b':0.}
    def loss(x):
        loga=x[0];bias=x[1] if kind=='platt' else 0.;z=np.exp(loga)*d+bias
        return np.mean(np.logaddexp(0,z)-y*z)+.01*(loga**2+bias**2)
    result=minimize(loss,np.zeros(2 if kind=='platt' else 1),method='L-BFGS-B',bounds=[(-3,3)]+([(-6,6)] if kind=='platt' else []))
    assert result.success or np.isfinite(result.fun)
    return {'a':float(np.exp(result.x[0])),'b':float(result.x[1]) if kind=='platt' else 0.}
def calibration(rows,z):
    d=z[:,1]-z[:,0];y=np.array([r['target'] for r in rows]);fold=np.array([r['video_id'] in FOLD0 for r in rows]);assert fold.any() and (~fold).any()
    scores={}
    for kind in ['identity','temperature','platt']:
        oof=np.zeros(len(rows))
        for value in [True,False]:
            held=fold==value;fit_mask=~held;param=fit(kind,d[fit_mask],y[fit_mask]);oof[held]=expit(param['a']*d[held]+param['b'])
        scores[kind]=metrics(y,oof)
    kind=min(scores,key=lambda k:(scores[k]['CE'],['identity','temperature','platt'].index(k)));param=fit(kind,d,y);p=expit(param['a']*d+param['b'])
    thresholds=np.unique(np.r_[0,.5,1,p]);tau=max(thresholds,key=lambda t:(metrics(y,p,t)['F1_positive'],-abs(t-.5)))
    return {'method':kind,**param,'threshold':float(tau),'oof_scores':scores,'fit_videos':sorted({r['video_id'] for r in rows}),
        'source':'432 held-out calibration windows; method by video-fold OOF CE; threshold by calibration F1','test_read':False}
def main():
    p=argparse.ArgumentParser()
    for k in ['root','data','model','psi','run','out','lock']:p.add_argument('--'+k,required=True)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False);(out/'STATUS').write_text('RUNNING')
    try:run(a,out)
    except Exception:(out/'STATUS').write_text('FAILED');(out/'error.txt').write_text(traceback.format_exc());raise
def run(a,out):
    root=Path(a.root);run=Path(a.run);lock=json.loads(Path(a.lock).read_text());assert run.name in lock['test_runs'];assert lock['configuration_locked_without_test']
    assert (run/'STATUS').read_text()=='COMPLETED';cfg=json.loads((run/'config.json').read_text());assert not cfg['probe']
    torch.set_num_threads(4);model,heads=initialize(a.model,a.psi,cfg,train=False);state=torch.load(run/'best.pt',map_location='cpu',weights_only=True);restore(model,heads,state);del state
    model.eval();heads.eval();inputs=Inputs(a.model,a.data);norm=json.loads((root/'data/ego_normalizer.json').read_text());start=time.time()
    def predict(rows,tag):
        z=[]
        with torch.inference_mode():
            for i,rs in enumerate(batches(rows,cfg['microbatch'])):
                logits,_=heads(inputs.features(model,inputs.pack(rs)),*numeric(rs,norm));z.extend(logits.float().cpu().tolist())
                if i%50==0:save(out/'progress.json',{'stage':tag,'samples':min((i+1)*cfg['microbatch'],len(rows)),'total':len(rows),'updated_unix':time.time()})
        return np.array(z)
    rows=read(root/'data/calibrate.jsonl');assert len(rows)==432 and all(r['split']=='val' for r in rows)
    z=predict(rows,'calibrate');cal=calibration(rows,z);save(out/'calibration.json',cal);save(out/'DECISION_LOCK.json',{'model_best_sha256':sha(run/'best.pt'),'calibration':cal,'test_read':False,'configuration_lock_sha256':sha(a.lock)})
    # Test samples are loaded only after every decision above has been frozen.
    rows=read(root/'data/test.jsonl');assert len(rows)==3816 and all(r['split']=='test' for r in rows);z=predict(rows,'test')
    raw=probabilities(z);p=expit(cal['a']*(z[:,1]-z[:,0])+cal['b']);y=np.array([r['target'] for r in rows])
    records=[{'sample_key':r['sample_key'],'video_id':r['video_id'],'target':r['target'],'logits':v.tolist(),'raw_p_cross':float(u),'calibrated_p_cross':float(q)} for r,v,u,q in zip(rows,z,raw,p)]
    assert len({r['sample_key'] for r in records})==3816
    (out/'test_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    save(out/'metrics.json',{'raw_fixed_0.5':metrics(y,raw),'calibrated_fixed_0.5':metrics(y,p),'calibrated_threshold':metrics(y,p,cal['threshold']),
        'samples':len(rows),'seconds':time.time()-start,'method':cal['method'],'calibration_and_test_disjoint':True})
    (out/'STATUS').write_text('COMPLETED')
if __name__=='__main__':main()
