"""Frozen-test inference: only 50 observed frames and map, no label reader."""
import argparse,concurrent.futures as cf,hashlib,json,os,pickle,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData,Batch
from av2.map.map_api import ArgoverseStaticMap
from av2.map.map_primitives import Polyline
from av2.utils.io import read_json_file
from .prepare import Extractor
from .cache import load_backbone,head_inputs
from .train import StrongSystem
from .fetch_maps import write
EXTRACTOR=None

def initialize(root):
 global EXTRACTOR
 torch.set_num_threads(1);EXTRACTOR=Extractor(root=root,split='test')

def prepare_one(task):
 file,out=map(Path,task);dest=out/(file.parent.name+'.pkl')
 if dest.exists():return file.parent.name
 df=pd.read_parquet(file);assert df.timestep.max()==49,'Test inputs must not include future observations'
 map_file=next(file.parent.glob('log_map_archive_*.json'));js=read_json_file(map_file)
 lines={x['id']:Polyline.from_json_data(x['centerline']) for x in js['lane_segments'].values()}
 data={'scenario_id':EXTRACTOR.get_scenario_id(df),'city':EXTRACTOR.get_city(df),'agent':EXTRACTOR.get_agent_features(df)}
 data.update(EXTRACTOR.get_map_features(ArgoverseStaticMap.from_json(map_file),lines))
 expected=set(df.loc[df.object_category>=2,'track_id'].astype(str));actual={str(s) for s,c in zip(data['agent']['id'],data['agent']['category']) if c>=2};assert expected==actual
 with dest.with_suffix('.tmp').open('wb') as f:pickle.dump(data,f,pickle.HIGHEST_PROTOCOL)
 dest.with_suffix('.tmp').replace(dest);return file.parent.name

def prepare(root):
 r=root/'test_evaluation';files=sorted((r/'inputs').rglob('scenario_*.parquet'));assert len(files)==24984,len(files)
 out=r/'processed';out.mkdir(exist_ok=True);ids=[]
 with cf.ProcessPoolExecutor(max_workers=8,initializer=initialize,initargs=(str(r),)) as pool:
  for i,sid in enumerate(pool.map(prepare_one,((str(f),str(out)) for f in files),chunksize=8)):
   ids.append(sid)
   if i%256==0:write(r/'prepare_progress.json',{'done':i+1,'total':len(files)})
 assert len(set(ids))==24984;write(r/'test_ids.json',ids);(r/'PREPARED').write_text('DONE\n')

def predict(root,shard):
 r=root/'test_evaluation';manifest=json.loads((r/'frozen_model.json').read_text());checkpoint=Path(manifest['checkpoint'])
 assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==manifest['sha256']
 model=StrongSystem.load_from_checkpoint(str(checkpoint),root=str(root),map_location='cpu',weights_only=False).cuda().eval();assert model.backbone is None
 backbone=load_backbone(root/'weights/donut.ckpt','cuda');torch.set_num_threads(2)
 ids=json.loads((r/'test_ids.json').read_text())[shard::2];folder=r/'predictions';folder.mkdir(exist_ok=True)
 with torch.inference_mode():
  for i,sid in enumerate(ids):
   dest=folder/(sid+'.npz')
   if not dest.exists():
    with (r/'processed'/f'{sid}.pkl').open('rb') as f:raw=pickle.load(f)
    data=Batch.from_data_list([HeteroData(raw)]).cuda();pred,pi=backbone(data);row=head_inputs(data,pred[-1]['pos'][0],pi,include_targets=False)
    b={k:row[k].unsqueeze(0) for k in ['hist','p0','v0','base','base_logits','road','road_valid']};b['agents']=torch.ones((1,len(row['hist'])),dtype=torch.bool,device='cuda')
    output=model.head(b);xy=output['xy'][0].permute(2,0,1,3)
    yaw=row['yaw'];c,s=yaw.cos(),yaw.sin();R=torch.stack([torch.stack([c,-s]),torch.stack([s,c])]);xy=xy@R.T+row['origin'];prob=output['score'][0].softmax(-1)
    assert torch.isfinite(xy).all() and torch.isfinite(prob).all()
    index=row['index'].cpu().numpy();tracks=np.array([raw['agent']['id'][j] for j in index])
    base=pred[-1]['pos'][0][row['index']];lp=pi[row['index']].log_softmax(-1).mean(0);base_prob=lp.softmax(-1)
    with dest.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,xy=xy.cpu().numpy(),probability=prob.cpu().numpy(),track_ids=tracks,baseline_xy=base.cpu().numpy(),baseline_probability=base_prob.cpu().numpy())
    dest.with_suffix('.tmp').replace(dest)
   if i%100==0 or i+1==len(ids):write(r/f'prediction_progress_{shard}.json',{'done':i+1,'total':len(ids),'time':time.time()})
 (r/f'PREDICTED_{shard}').write_text('DONE\n')

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--shard',type=int);args=ap.parse_args();root=Path(args.root)
 if args.shard is None:prepare(root)
 else:predict(root,args.shard)
