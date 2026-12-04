"""Complete map download, checked against the already frozen official manifests."""
import argparse
import concurrent.futures as futures
import hashlib
import json
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
import requests

BASE = 'https://argoverse.s3.amazonaws.com/'
LOCAL = threading.local()
NS = {'s': 'http://s3.amazonaws.com/doc/2006-03-01/'}


def write(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def get(url, **kwargs):
    if not hasattr(LOCAL, 'session'):
        LOCAL.session = requests.Session()
    for attempt in range(8):
        try:
            r = LOCAL.session.get(url, timeout=(15, 90), **kwargs)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 30))


def list_shard(out, split, prefix):
    path = out / f'map_listing_{split}_{prefix}.json'
    state = json.loads(path.read_text()) if path.exists() else {'objects': [], 'complete': False, 'token': None}
    while not state['complete']:
        params = {'list-type': '2', 'prefix': f'datasets/av2/motion-forecasting/{split}/{prefix}', 'max-keys': 1000}
        if state['token']:
            params['continuation-token'] = state['token']
        tree = ET.fromstring(get(BASE, params=params))
        for obj in tree.findall('s:Contents', NS):
            key = obj.findtext('s:Key', namespaces=NS)
            if key.endswith('.json'):
                state['objects'].append({'key': key, 'bytes': int(obj.findtext('s:Size', namespaces=NS)),
                                         'etag': obj.findtext('s:ETag', namespaces=NS).strip('"')})
        state['complete'] = tree.findtext('s:IsTruncated', namespaces=NS) == 'false'
        state['token'] = tree.findtext('s:NextContinuationToken', namespaces=NS)
        if not state['complete'] and not state['token']:
            raise RuntimeError('Incomplete listing')
        write(path, state)
    return state['objects']


def download(task):
    out, old, split, obj = task
    sid = obj['key'].split('/')[-2]
    dest = out / 'raw' / split / sid
    dest.mkdir(parents=True, exist_ok=True)
    p = dest / Path(obj['key']).name
    b = p.read_bytes() if p.exists() else get(BASE + obj['key'])
    if len(b) != obj['bytes'] or ('-' not in obj['etag'] and hashlib.md5(b).hexdigest() != obj['etag']):
        raise RuntimeError('Map checksum mismatch: ' + sid)
    if not p.exists():
        temp = p.with_suffix('.tmp')
        temp.write_bytes(b)
        temp.replace(p)
    raw = old / 'raw' / split / f'scenario_{sid}.parquet'
    if not raw.exists():
        raise RuntimeError('Missing existing parquet: ' + sid)
    link = dest / raw.name
    if not link.exists():
        link.symlink_to(raw)
    return len(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--old', required=True)
    args = ap.parse_args()
    out, old = Path(args.out), Path(args.old)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        for split in ['val', 'train']:
            frozen = json.loads((old / f'manifest_{split}.json').read_text())
            assert frozen['complete']
            expected = {x['key'].split('/')[-2] for x in frozen['objects']}
            if (out / f'MAPS_READY_{split}').exists():
                continue
            write(out / 'map_progress.json', {'phase': 'listing_maps', 'split': split, 'expected': len(expected)})
            with futures.ThreadPoolExecutor(max_workers=16) as pool:
                groups = list(pool.map(lambda p: list_shard(out, split, p), '0123456789abcdef'))
            objects = sorted([o for g in groups for o in g], key=lambda x: x['key'])
            actual = [o['key'].split('/')[-2] for o in objects]
            if len(actual) != len(set(actual)) or set(actual) != expected:
                raise RuntimeError('Map IDs must exactly match complete official trajectory IDs')
            write(out / f'map_manifest_{split}.json', {'complete': True, 'objects': objects})
            total_bytes = 0
            with futures.ThreadPoolExecutor(max_workers=24) as pool:
                tasks = ((out, old, split, o) for o in objects)
                for i, size in enumerate(pool.map(download, tasks)):
                    total_bytes += size
                    if (i + 1) % 256 == 0 or i + 1 == len(objects):
                        status = {'phase': 'download_maps', 'split': split, 'complete': i + 1,
                                  'total': len(objects), 'bytes': total_bytes, 'elapsed': time.time() - started}
                        write(out / 'map_progress.json', status)
                        print(json.dumps(status), flush=True)
            (out / f'MAPS_READY_{split}').write_text(str(len(objects)))
        (out / 'MAPS_READY').write_text('COMPLETE\n')
    except BaseException:
        (out / 'map_error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
