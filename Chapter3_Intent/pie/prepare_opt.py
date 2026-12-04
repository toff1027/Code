import argparse,collections,json,xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from protocol import read,save,sha
from model_opt import ego_values
CALIBRATE={'set05_video_0001','set06_video_0001','set06_video_0004','set06_video_0007'}
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--annotations',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out);root.mkdir(exist_ok=True,parents=True)
    rows=read(a.manifest);groups={'train':[],'select':[],'calibrate':[],'test':[]}
    for r in rows:groups[r['split'] if r['split']!='val' else ('calibrate' if r['video_id'] in CALIBRATE else 'select')].append(r)
    assert [len(groups[k]) for k in ['train','select','calibrate','test']]==[4770,900,432,3816]
    for k,rs in groups.items():(root/(k+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rs))
    assert not {r['video_id'] for r in groups['select']}&{r['video_id'] for r in groups['calibrate']}
    values=np.concatenate([ego_values(r) for r in groups['train']]);save(root/'ego_normalizer.json',{'mean':values.mean(0).tolist(),'std':np.maximum(values.std(0),1e-3).tolist(),'units':['m/s','m/s^2'],'fit_split':'train only','clip_zscore':10})
    needs=collections.defaultdict(list)
    for r in groups['train']:needs[(r['set_id'],r['source_video'])].append(r)
    targets={};valid=0;missing=0
    with ZipFile(a.annotations) as z:
        for (sid,vid),rs in needs.items():
            xml=ET.fromstring(z.read(f'annotations/{sid}/{vid}_annt.xml'));tracks={}
            for t in xml.findall('track'):
                if t.get('label')!='pedestrian':continue
                bs=t.findall('box');pid=bs[0].findtext('./attribute[@name="id"]')
                tracks[pid]={int(b.get('frame')):[float(b.get(k)) for k in ['xtl','ytl','xbr','ybr']] for b in bs if b.get('outside')!='1'}
            for r in rs:
                last=r['full_observations'][-1];norm=np.array([r['width'],r['height']]*2);base=np.array(last['bbox'])/norm;target=[];mask=[]
                for horizon in [15,30]:
                    box=tracks[r['agent_id']].get(last['frame']+horizon)
                    if box is None:target.append([0]*4);mask.append([0]*4);missing+=1
                    else:target.append(((np.array(box)/norm-base)*100).tolist());mask.append([1]*4);valid+=1
                targets[r['sample_key']]={'target':target,'mask':mask}
    save(root/'future_train_targets.json',targets)
    save(root/'protocol.json',{'roles':{k:{'samples':len(v),'positive':sum(r['target'] for r in v),'videos':sorted({r['video_id'] for r in v})} for k,v in groups.items()},
        'source_manifest_sha256':sha(a.manifest),'future_annotation_sha256':sha(a.annotations),'aux_valid_horizons':valid,'aux_missing_horizons':missing,
        'aux_scope':'Only training labels; +15/+30 actual frames; normalized box displacement in image-percent units. Never model input.',
        'calibration_unused_during_model_selection':True,'test_read_by_training':False})
if __name__=='__main__':main()
