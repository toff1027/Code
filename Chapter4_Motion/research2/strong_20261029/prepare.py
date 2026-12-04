"""Reuse official DONUT preprocessing, with complete scene/actor coverage."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import pickle
import time
import traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from datasets.argoverse_v2_dataset import ArgoverseV2Dataset
from av2.map.map_api import ArgoverseStaticMap
from av2.map.map_primitives import Polyline
from av2.utils.io import read_json_file
from .fetch_maps import write


class Extractor(ArgoverseV2Dataset):
    def _download(self):
        pass

    def _process(self):
        pass


EXTRACTOR = None


def initialize(root, split):
    global EXTRACTOR
    torch.set_num_threads(1)
    EXTRACTOR = Extractor(root=root, split=split)


def process(task):
    root, split, sid = task
    root = Path(root)
    output = root / 'processed' / split / f'{sid}.pkl'
    if output.exists():
        return sid
    raw = root / 'raw' / split / sid
    df = pd.read_parquet(raw / f'scenario_{sid}.parquet')
    map_path = next(raw.glob('log_map_archive_*.json'))
    js = read_json_file(map_path)
    centerlines = {v['id']: Polyline.from_json_data(v['centerline']) for v in js['lane_segments'].values()}
    api = ArgoverseStaticMap.from_json(map_path)
    data = {'scenario_id': EXTRACTOR.get_scenario_id(df), 'city': EXTRACTOR.get_city(df),
            'agent': EXTRACTOR.get_agent_features(df)}
    data.update(EXTRACTOR.get_map_features(api, centerlines))
    agent = data['agent']
    official = set(df.loc[df.object_category >= 2, 'track_id'].astype(str))
    processed = {str(tid) for i, tid in enumerate(agent['id']) if int(agent['category'][i]) >= 2}
    if official != processed:
        raise RuntimeError(f'Scored actor lost: {sid}')
    scored = agent['category'] >= 2
    if not scored.any() or not agent['predict_mask'][scored, 50:].all():
        raise RuntimeError(f'Incomplete scored future: {sid}; must inspect official protocol, never silently filter')
    if agent['position'].shape[1] != 110:
        raise RuntimeError('Time protocol mismatch')
    tmp = output.with_suffix('.tmp')
    with tmp.open('wb') as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(output)
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    root = Path(args.root)
    try:
        for split in ['val', 'train']:
            while not (root / f'MAPS_READY_{split}').exists():
                if (root / 'map_error.txt').exists():
                    raise RuntimeError('Map preparation failed')
                time.sleep(20)
            if (root / f'PROCESSED_READY_{split}').exists():
                continue
            manifest = json.loads((root / f'map_manifest_{split}.json').read_text())
            ids = [x['key'].split('/')[-2] for x in manifest['objects']]
            (root / 'processed' / split).mkdir(parents=True, exist_ok=True)
            started = time.time()
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers,
                    initializer=initialize, initargs=(str(root), split)) as pool:
                for i, _ in enumerate(pool.map(process, ((str(root), split, sid) for sid in ids), chunksize=8)):
                    if (i + 1) % 256 == 0 or i + 1 == len(ids):
                        status = {'phase': 'official_preprocessing', 'split': split,
                                  'done': i + 1, 'total': len(ids), 'seconds': time.time() - started}
                        write(root / 'preprocess_progress.json', status)
                        print(json.dumps(status), flush=True)
            write(root / f'{split}_ids.json', ids)
            (root / f'PROCESSED_READY_{split}').write_text(str(len(ids)))
        (root / 'PROCESSED_READY').write_text('COMPLETE\n')
    except BaseException:
        (root / 'preprocess_error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
