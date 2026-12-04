"""Official AV2 metric primitives, full validation, and fixed two-seed ensemble."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
import torch
from av2.datasets.motion_forecasting.eval.metrics import (
    compute_world_ade, compute_world_fde, compute_world_misses, compute_world_brier_fde,
    compute_ade, compute_fde)
from .data import CachedScenes, collate_cached
from .fetch_maps import write


def official_world_metrics(xy, prob, gt):
    ade = compute_world_ade(xy, gt)
    fde = compute_world_fde(xy, gt)
    winner = fde.argmin()
    missed = compute_world_misses(xy, gt)[:, winner]
    return {'avgMinADE6': float(ade[winner]), 'avgMinFDE6': float(fde[winner]),
            'avgBrierMinFDE6': float(compute_world_brier_fde(xy, gt, prob)[winner]),
            'ActorMR6': float(missed.mean()), 'missed_actors': int(missed.sum()),
            'actors': len(gt), 'top1ADE': float(ade[prob.argmax()])}


def nms_worlds(xy, prob):
    """12 complete worlds -> 6. Uses only predictions and scores, never GT."""
    order = np.argsort(-prob, kind='stable').tolist()
    selected, deferred = [], []
    for candidate in order:
        if all(np.linalg.norm(xy[:, candidate, -1] - xy[:, old, -1], axis=-1).mean() >= 1. for old in selected):
            selected.append(candidate)
        else:
            deferred.append(candidate)
        if len(selected) == 6:
            break
    if len(selected) < 6:
        selected.extend(x for x in order if x not in selected)
        selected = selected[:6]
    probability = prob[selected] / prob[selected].sum()
    return xy[:, selected], probability


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--baseline', action='store_true')
    ap.add_argument('--checkpoints', nargs='*', default=[])
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    dataset = CachedScenes(root, 'val', args.limit)
    if not args.limit and len(dataset) != 24988:
        raise RuntimeError('Incomplete validation cohort')
    systems = []
    if not args.baseline:
        from .train import StrongSystem
        for path in args.checkpoints:
            systems.append(StrongSystem.load_from_checkpoint(path, root=str(root), map_location='cpu', weights_only=False).to('cuda').eval())
        if len(systems) not in [1, 2]:
            raise ValueError('One model or the fixed two-seed ensemble is required')
    rows, focal_rows = [], []
    with torch.inference_mode():
        for i, sid in enumerate(dataset.ids):
            scene = dataset[i]
            with np.load(root / 'cache/val' / f'{sid}.npz') as f:
                category = f['category']
            gt = scene['future'].numpy()
            if args.baseline:
                xy = scene['base'].numpy()
                p = scene['base_logits'].softmax(-1).numpy()
                world_logp = np.log(p.clip(1e-8)).mean(0)
                probability = np.exp(world_logp - world_logp.max())
                probability /= probability.sum()
                fi = np.flatnonzero(category == 3)[0]
                fde = compute_fde(xy[fi], gt[fi])
                ade = compute_ade(xy[fi], gt[fi])
                best = fde.argmin()
                focal_rows.append({'minADE6': float(ade[best]), 'minFDE6': float(fde[best]),
                    'MR6': float(fde.min() > 2), 'brierMinFDE6': float(fde[best] + (1-p[fi, best])**2)})
            else:
                cached = {k: v.to('cuda') if torch.is_tensor(v) else v for k, v in collate_cached([scene]).items()}
                raw = None
                worlds, probs = [], []
                for model in systems:
                    if model.backbone is not None and raw is None:
                        from torch_geometric.data import HeteroData, Batch
                        with (root / 'data/processed/val' / f'{sid}.pkl').open('rb') as f:
                            raw = Batch.from_data_list([HeteroData(pickle.load(f))]).to('cuda')
                    b, output, _ = model(raw if model.backbone is not None else cached)
                    worlds.append(output['xy'][0].permute(2, 0, 1, 3).cpu().numpy())
                    probs.append(output['score'][0].softmax(-1).cpu().numpy() / len(systems))
                xy, probability = np.concatenate(worlds, 1), np.concatenate(probs)
                if len(systems) == 2:
                    xy, probability = nms_worlds(xy, probability)
            metrics = official_world_metrics(xy, probability, gt)
            rows.append(metrics | {'id': sid})
            if i < 64 and not args.baseline:
                np.savez_compressed(out / f'example_{i:03d}.npz', xy=xy, probability=probability, future=gt)
            if i % 500 == 0 or i + 1 == len(dataset):
                write(out / 'progress.json', {'done': i + 1, 'total': len(dataset)})
    summary = {k: float(np.mean([row[k] for row in rows])) for k in
               ['avgMinADE6', 'avgMinFDE6', 'avgBrierMinFDE6', 'ActorMR6', 'top1ADE']}
    summary['ActorMR6_actor_weighted'] = sum(r['missed_actors'] for r in rows) / sum(r['actors'] for r in rows)
    if focal_rows:
        summary['native_focal_metrics'] = {k: float(np.mean([r[k] for r in focal_rows])) for k in focal_rows[0]}
    summary.update(scenes=len(rows), scored_actors=sum(r['actors'] for r in rows), K=6, dt=.1,
        full_official_validation=not bool(args.limit), official_av2_metric_primitives=True,
        scope='native DONUT focal metrics; same-index joint assembly baseline' if args.baseline else 'trained coherent joint worlds',
        ensemble_checkpoints=args.checkpoints, ensemble_rule='two-seed, equal model weight, joint endpoint NMS1m, retain6' if len(systems)==2 else None,
        validation_used_for_model_selection=True, test_evaluated=False)
    write(out / 'metrics.json', summary)
    write(out / 'scene_metrics.json', rows)
    (out / 'COMPLETED').write_text('DONE\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
