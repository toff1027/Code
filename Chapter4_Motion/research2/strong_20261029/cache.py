"""Frozen pretrained predictions, full scored actors and map-aware head inputs."""
import argparse
import hashlib
import json
import pickle
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData
from predictors import Donut
from .fetch_maps import write
from .stability import StableVonMisesNLLLoss


def load_backbone(path, device):
    ap = argparse.ArgumentParser()
    Donut.add_model_specific_args(ap)
    model = Donut(**vars(ap.parse_args([])))
    state = torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['state_dict'], strict=True)
    model.loss_fn_head = StableVonMisesNLLLoss(reduction='none')
    # Keep every graph edge selected by the author's radius rules in training.
    model.proposer.edge_limit = 1.
    if model.refine:
        model.refiner.edge_limit = 1.
    return model.to(device).eval()


def head_inputs(data, proposals, logits, include_targets=True):
    """Labels are stored separately; input tensors only use observations/predictions."""
    a = data['agent']
    index = torch.where(a['category'] >= 2)[0]
    focal = torch.where(a['category'] == 3)[0][0]
    origin = a['position'][focal, 49, :2]
    yaw = a['heading'][focal, 49]
    c, s = yaw.cos(), yaw.sin()
    R = torch.stack([torch.stack([c, -s]), torch.stack([s, c])])
    xy = (a['position'][index, :50, :2] - origin) @ R
    vel = a['velocity'][index, :50, :2] @ R
    angle = a['heading'][index, :50] - yaw
    valid = a['valid_mask'][index, :50]
    hist = torch.cat([(xy - xy[:, -1:]) / 20, vel / 10, angle.sin()[..., None],
                      angle.cos()[..., None], (a['type'][index].float() / 9)[:, None, None].expand(-1, 50, -1),
                      xy / 50, valid.float()[..., None]], -1)
    hist = hist * valid[..., None]
    p0 = xy[:, -1]
    base = (proposals[index] - origin) @ R
    polygons = data['map_polygon']
    map_pos = (polygons['position'][:, :2] - origin) @ R
    dist = torch.cdist(p0, map_pos)
    near = dist.topk(min(32, len(map_pos)), largest=False).indices
    relative = map_pos[near] - p0[:, None]
    orientation = polygons['orientation'][near] - yaw
    road = torch.cat([relative / 50, orientation.sin()[..., None], orientation.cos()[..., None],
                      polygons['type'][near, None].float() / 3,
                      polygons['is_intersection'][near, None].float() / 2,
                      relative.norm(dim=-1, keepdim=True) / 50], -1)
    road_valid = relative.norm(dim=-1) <= 100
    if not include_targets:
        return {'hist': hist, 'p0': p0, 'v0': vel[:, -1], 'base': base,
                'base_logits': logits[index], 'road': road, 'road_valid': road_valid,
                'origin': origin, 'yaw': yaw, 'index': index, 'category': a['category'][index]}
    future = (a['position'][index, 50:, :2] - origin) @ R
    velocity3 = a['velocity'][index, 79, :2].norm(dim=-1)
    speed0 = vel[:, -1].norm(dim=-1)
    turn = a['heading'][index, 79] - a['heading'][index, 49]
    turn = torch.atan2(turn.sin(), turn.cos())
    label = torch.ones(len(index), dtype=torch.long, device=p0.device)
    label = torch.where(velocity3 - speed0 < -1, 5, label)
    label = torch.where(velocity3 - speed0 > 1, 4, label)
    label = torch.where((speed0 >= 1) & (turn < -np.pi / 6), 3, label)
    label = torch.where((speed0 >= 1) & (turn > np.pi / 6), 2, label)
    label = torch.where(velocity3 < .5, 0, label)
    fields = {'hist': hist, 'p0': p0, 'v0': vel[:, -1], 'base': base,
              'base_logits': logits[index], 'road': road, 'road_valid': road_valid,
              'future': future, 'valid': a['predict_mask'][index, 50:], 'label': label,
              'category': a['category'][index], 'origin': origin, 'yaw': yaw,
              'index': index}
    return fields


def joint_metrics(xy, probability, target):
    # [N,K,T,2], all official scored actors have complete target horizons.
    error = (xy - target[:, None]).norm(dim=-1)
    ade = error.mean((0, 2))
    fde = error[:, :, -1].mean(0)
    winner = fde.argmin()
    return {'avgMinADE6': float(ade[winner]), 'avgMinFDE6': float(fde[winner]),
            'ActorMR6': float((error[:, winner, -1] > 2).float().mean()),
            'avgBrierMinFDE6': float(fde[winner] + (1 - probability[winner]) ** 2),
            'top1ADE': float(ade[probability.argmax()])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--shard', type=int, required=True)
    ap.add_argument('--shards', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--split', choices=['val', 'train', 'both'], default='both')
    args = ap.parse_args()
    root = Path(args.root)
    torch.set_num_threads(2)
    try:
        model = load_backbone(root / 'weights/donut.ckpt', 'cuda')
        for split in (['val', 'train'] if args.split == 'both' else [args.split]):
            while not (root / 'data' / f'PROCESSED_READY_{split}').exists():
                if (root / 'data/preprocess_error.txt').exists():
                    raise RuntimeError('Preprocessing failed')
                time.sleep(20)
            ids = json.loads((root / 'data' / f'{split}_ids.json').read_text())[args.shard::args.shards]
            if args.limit:
                ids = ids[:args.limit]
            folder = root / 'cache' / split
            folder.mkdir(parents=True, exist_ok=True)
            started = time.time()
            for i, sid in enumerate(ids):
                dest = folder / f'{sid}.npz'
                if not dest.exists():
                    with (root / 'data/processed' / split / f'{sid}.pkl').open('rb') as f:
                        raw = pickle.load(f)
                    data = Batch.from_data_list([HeteroData(raw)]).to('cuda')
                    with torch.inference_mode():
                        pred, pi = model(data)
                        result = head_inputs(data, pred[-1]['pos'][0], pi)
                    arrays = {k: v.cpu().numpy() for k, v in result.items()}
                    arrays['track_ids'] = np.array([raw['agent']['id'][j] for j in arrays['index']])
                    with dest.with_suffix('.tmp').open('wb') as f:
                        np.savez_compressed(f, **arrays)
                    dest.with_suffix('.tmp').replace(dest)
                if i % 100 == 0 or i + 1 == len(ids):
                    status = {'split': split, 'shard': args.shard, 'done': i + 1, 'total': len(ids),
                              'seconds': time.time() - started, 'peak_memory_MiB': torch.cuda.max_memory_allocated() / 2**20}
                    write(root / f'cache_progress_{args.shard}.json', status)
                    print(json.dumps(status), flush=True)
            if not args.limit:
                (root / f'CACHE_READY_{split}_{args.shard}').write_text(str(len(ids)))
    except BaseException:
        (root / f'cache_error_{args.shard}.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
