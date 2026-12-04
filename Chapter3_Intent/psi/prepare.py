"""Same train/selection/calibration videos as previous full-train protocol; all 15 views."""
import argparse,hashlib,json,subprocess,time
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from protocol import read,save

def main():
    p=argparse.ArgumentParser()
    for n in ['source','dataset','out']:p.add_argument('--'+n,required=True)
    p.add_argument('--test',action='store_true');a=p.parse_args();out=Path(a.out);dataset=Path(a.dataset)
    rows=read(Path(a.source)/'manifest.jsonl');assert not (out/('test_manifest.jsonl' if a.test else 'manifest.jsonl')).exists()
    if a.test:assert all(r['role']=='test' and 147<=int(r['video_id'][-4:])<=204 for r in rows)
    else:assert {r['role'] for r in rows}=={'fit','select','calibrate'} and sum(r['role']=='fit' for r in rows)==1639
    reasons={'fit':[],'select':[]};cache={};started=time.time()
    for vid in sorted({r['video_id'] for r in rows}):
        rs=[r for r in rows if r['video_id']==vid]
        ann=dataset/'trainval/annotations/cognitive_annotation_key_frame'/vid/'pedestrian_intent.json'
        raw=json.loads(ann.read_text());wanted=set()
        for r in rs:
            ped=raw['pedestrians'][r['agent_id']];lookup=dict(zip(ped['observed_frames'],ped['cv_annotations']['bboxes']))
            fs=list(range(r['observation_start_frame'],r['t0_frame']+1));assert len(fs)==15 and all(f in lookup for f in fs)
            r['full_observations']=[{'frame':f,'bbox':lookup[f],'t_rel':(f-r['t0_frame'])/r['fps']} for f in fs];wanted.update(fs)
            if not a.test and r['role'] in reasons:
                for annotator,annr in ped['cognitive_annotations'].items():
                    for i,f in enumerate(ped['observed_frames']):
                        if fs[0]<=f<=fs[-1] and annr['key_frame'][i] and isinstance(annr['description'][i],str) and annr['description'][i].strip() and annr['intent'][i] in ['not_cross','not_sure','cross']:
                            reasons[r['role']].append({'sample_key':r['sample_key'],'opinion':annr['intent'][i],'reason':annr['description'][i].strip(),'annotator':annotator,'annotation_frame':f,'supervision':'historical opinion-conditioned human rationale; no frame/region grounding labels'})
        tmp=out/'decoded'/vid;tmp.mkdir(parents=True,exist_ok=False)
        fs=sorted(wanted);expr='+'.join(f'eq(n\\,{i})' for i in fs)
        subprocess.run(['ffmpeg','-v','error','-threads','2','-i',str(dataset/'trainval/videos'/(vid+'.mp4')),'-vf','select='+expr,'-vsync','0','-q:v','2',str(tmp/'%05d.jpg')],check=True)
        images=sorted(tmp.glob('*.jpg'));assert len(images)==len(fs);mapping=dict(zip(fs,images))
        dest=out/'views'/vid;dest.mkdir(parents=True,exist_ok=True)
        for r in rs:
            key=hashlib.sha256(r['sample_key'].encode()).hexdigest()[:16]
            for j,o in enumerate(r['full_observations']):
                with Image.open(mapping[o['frame']]) as im:context=im.convert('RGB')
                x1,y1,x2,y2=o['bbox'];pad=max(8,(x2-x1)*.15)
                target=context.crop((max(0,x1-pad),max(0,y1-pad),min(context.width,x2+pad),min(context.height,y2+pad)))
                ImageDraw.Draw(context).rectangle((x1,y1,x2,y2),outline='red',width=3)
                for name,image,size in [('target',target,(224,224)),('context',context,(384,224))]:
                    ImageOps.pad(image,size,color='white').save(dest/(key+f'_{j}_{name}.jpg'),quality=90)
        for f in images:f.unlink()
        tmp.rmdir();print(json.dumps({'video':vid,'windows':len(rs),'seconds':time.time()-started}),flush=True)
    manifest=out/('test_manifest.jsonl' if a.test else 'manifest.jsonl');manifest.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    if not a.test:
        for role,items in reasons.items():(out/('reason_'+role+'.jsonl')).write_text(''.join(json.dumps(i)+'\n' for i in items))
    save(out/('test_data_audit.json' if a.test else 'data_audit.json'),{'samples':len(rows),'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest(),
        'source_manifest_sha256':hashlib.sha256((Path(a.source)/'manifest.jsonl').read_bytes()).hexdigest(),
        'roles':{role:sum(r['role']==role for r in rows) for role in sorted({r['role'] for r in rows})},
        'views_per_window':30,'per_view_resolution':{'target':[224,224],'context':[384,224]},'reason_counts':{k:len(v) for k,v in reasons.items()},
        'test':a.test,'test_or_calibration_rationale_fields_used':False,'seconds':time.time()-started,
        'note':'new individual-frame input; new baseline required, old collage results are not a controlled encoder comparison'})
    (out/('TEST_DATA_STATUS' if a.test else 'DATA_STATUS')).write_text('COMPLETED')

if __name__=='__main__':main()
