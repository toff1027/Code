"""Read published ground truth only after all frozen predictions exist."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .evaluate import official_world_metrics
from .fetch_maps import write

def main(root):
 r=root/'test_evaluation'
 assert all((r/f'PREDICTED_{i}').exists() for i in [0,1])
 ids=json.loads((r/'test_ids.json').read_text());assert len(ids)==24984
 labels=pd.read_parquet(r/'labels.parquet');assert set(labels.scenario_id)==set(ids)
 assert not labels.duplicated(['scenario_id','track_id']).any()
 rows=[];bases=[];prediction_rows=[]
 schema=pa.schema([('scenario_id',pa.string()),('track_id',pa.string()),('probability',pa.float64()),('predicted_trajectory_x',pa.list_(pa.float64())),('predicted_trajectory_y',pa.list_(pa.float64()))])
 with pq.ParquetWriter(r/'test_predictions.parquet',schema,compression='zstd') as writer:
  for i,(sid,g) in enumerate(labels.groupby('scenario_id',sort=True)):
   with np.load(r/'predictions'/f'{sid}.npz') as f:
    tracks=f['track_ids'].astype(str).tolist();assert len(set(tracks))==len(tracks) and set(tracks)==set(g.track_id.astype(str)),sid
    g=g.assign(track_id=g.track_id.astype(str)).set_index('track_id').loc[tracks]
    gt=np.stack([np.stack(g.gt_trajectory_x.to_list()),np.stack(g.gt_trajectory_y.to_list())],-1);assert gt.shape==(len(tracks),60,2)
    xy,prob=f['xy'],f['probability'];base,bp=f['baseline_xy'],f['baseline_probability']
    assert xy.shape==(len(tracks),6,60,2) and np.isfinite(xy).all() and np.isclose(prob.sum(),1)
    rows.append({'scenario_id':sid,**official_world_metrics(xy,prob,gt)})
    bases.append({'scenario_id':sid,**official_world_metrics(base,bp,gt)})
    for j,tid in enumerate(tracks):
     for k in range(6):prediction_rows.append({'scenario_id':sid,'track_id':tid,'probability':float(prob[k]),'predicted_trajectory_x':xy[j,k,:,0].astype(float).tolist(),'predicted_trajectory_y':xy[j,k,:,1].astype(float).tolist()})
   if (i+1)%256==0 or i+1==len(ids):
    writer.write_table(pa.Table.from_pylist(prediction_rows,schema=schema));prediction_rows=[]
    write(r/'scoring_progress.json',{'done':i+1,'total':len(ids)})
 def summarize(records):
  result={k:float(np.mean([x[k] for x in records])) for k in ['avgMinADE6','avgMinFDE6','avgBrierMinFDE6','ActorMR6','top1ADE']}
  result.update(scenes=len(records),scored_actors=sum(x['actors'] for x in records),ActorMR6_actor_weighted=sum(x['missed_actors'] for x in records)/sum(x['actors'] for x in records))
  return result
 report={'model':summarize(rows),'native_same_index_assembly_baseline':summarize(bases),'split':'official test','full_test':True,'test_tuning':False,'frozen_model':json.loads((r/'frozen_model.json').read_text()),'label_source':json.loads((r/'labels.parquet.provenance.json').read_text()),'evaluation':'local evaluation using official AV2 metric primitives and publicly released multi-world test annotations','K':6,'horizon_frames':60,'world_selection':'minimum mean actor FDE; ADE/MR/Brier evaluated on that same world','ActorMR_aggregation':'scene mean; actor-weighted variant also reported','leaderboard_submission':False}
 assert len(rows)==24984 and report['model']['scored_actors']==len(labels)
 write(r/'test_metrics.json',report);write(r/'test_scene_metrics.json',rows);write(r/'test_baseline_scene_metrics.json',bases)
 (r/'COMPLETED').write_text('DONE\n');print(json.dumps(report),flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);a=ap.parse_args();main(Path(a.root))
