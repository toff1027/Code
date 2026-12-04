"""Free-rollout evaluation and separate checkpoint-only inference entry point."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from .config import ModelConfig
from .data import load_data, tensor_batch
from .model import FullWorldModel
from .relations import relation_targets, RELATION_NAMES


def finite_json(value):
    if isinstance(value, dict):
        return {k: finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def trajectory_metrics(xy, probability, arr):
    valid = arr['valid'] & arr['agents'][:, None]
    error = np.linalg.norm(xy - arr['future'][:, None], axis=-1)
    ade = (error * valid[:, None]).sum((2, 3)) / valid.sum((1, 2)).clip(1)[:, None]
    endpoint = valid[:, -1]
    fde = (error[:, :, -1] * endpoint[:, None]).sum(-1) / endpoint.sum(-1).clip(1)[:, None]
    top = probability.argmax(-1)
    row = np.arange(len(top))
    values = {'joint_minADE6_m': ade.min(-1),
              'joint_minFDE6_m': np.where(endpoint.any(-1), fde.min(-1), np.nan),
              'top_score_ADE_m': ade[row, top], 'probability_weighted_ADE_m': (ade * probability).sum(-1),
              'mode_set_meanADE_m': ade.mean(-1)}
    k, n = xy.shape[1], xy.shape[3]
    end_distance = np.linalg.norm(xy[:, :, None, -1] - xy[:, None, :, -1], axis=-1)
    mode_pairs = np.triu(np.ones((k, k), bool), 1)[None, :, :, None] & arr['agents'][:, None, None]
    values['endpoint_pair_diversity_m'] = (end_distance * mode_pairs).sum((1, 2, 3)) / mode_pairs.sum((1, 2, 3)).clip(1)
    distance = np.linalg.norm(xy[:, :, :, :, None] - xy[:, :, :, None], axis=-1)
    pair_mask = valid[:, :, :, None] & valid[:, :, None, :] & np.triu(np.ones((n, n), bool), 1)[None, None]
    near = (distance < 1.5) & pair_mask[:, None]
    values['scene_proximity_lt1p5_rate'] = near.any((2, 3, 4)).mean(-1)
    for t in [3, 7, 11]:
        if t < xy.shape[2]:
            mask = valid[:, :t + 1]
            curve = (error[:, :, :t + 1] * mask[:, None]).sum((2, 3)) / mask.sum((1, 2)).clip(1)[:, None]
            values[f'joint_minADE_{(t + 1) * 0.5:g}s_m'] = curve.min(-1)
    summary = {key: float(np.nanmean(value)) if np.isfinite(value).any() else None for key, value in values.items()}
    return summary, values, ade


@torch.no_grad()
def evaluate(model, arr, device, batch_size=16):
    model.eval()
    collect = {key: [] for key in ['xy', 'probability', 'quality', 'route_weights',
                                  'edge_strength', 'relation_probability', 'relation_label',
                                  'relation_target_mask', 'relation_candidate', 'conflict_anchor',
                                  'discrepancy', 'coarse_discrepancy', 'feedback']}
    latencies = []
    for start in range(0, len(arr['hist']), batch_size):
        b = tensor_batch(arr, slice(start, start + batch_size), device)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        before = time.perf_counter()
        output = model.predict(b)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - before) * 1000)
        label, mask = relation_targets(b['future'], b['valid'], b['p0'], output['geometry'], model.config)
        values = {key: output[key] for key in ['xy', 'quality', 'route_weights', 'edge_strength',
                                              'discrepancy', 'coarse_discrepancy', 'feedback']}
        values.update(probability=output['score_logits'].softmax(-1),
                      relation_probability=output['relation_logits'].softmax(-1),
                      relation_label=label, relation_target_mask=mask,
                      relation_candidate=output['geometry']['candidate'],
                      conflict_anchor=output['geometry']['anchor'])
        for key, value in values.items():
            collect[key].append(value.cpu().numpy())
    result = {key: np.concatenate(value) for key, value in collect.items()}
    summary, scene_values, ade = trajectory_metrics(result['xy'], result['probability'], arr)
    top = result['probability'].argmax(-1)
    row = np.arange(len(top))
    mask = result['relation_target_mask']
    rel_error = (result['relation_probability'][row, top].argmax(-1) != result['relation_label']) & mask
    known = (arr['label'] >= 0) & arr['agents']
    correct_intent = (arr['intent'].argmax(-1) == arr['label']) & (arr['intent'].sum(-1) > 0)
    candidate = np.triu(result['relation_candidate'], 1)[:, None]
    total_candidates = candidate.sum() * model.config.modes
    summary.update({'relation_proxy_error_top_score': float(rel_error.sum() / mask.sum()) if mask.any() else None,
                    'relation_proxy_pairs': int(mask.sum()),
                    'relation_candidate_pairs': int(candidate.sum()),
                    'quality_brier': float(((result['quality'] - correct_intent) ** 2)[known].mean()),
                    'quality_mean': float(result['quality'][arr['agents']].mean()),
                    'consistency_before_feedback': float((result['coarse_discrepancy'] * candidate).sum() / total_candidates) if total_candidates else None,
                    'consistency_after_feedback': float((result['discrepancy'] * candidate).sum() / total_candidates) if total_candidates else None,
                    'validation_scenes': len(arr['hist']), 'K': model.config.modes,
                    'batch_size_for_latency': batch_size,
                    'batch_latency_ms_p50': float(np.median(latencies)),
                    'batch_latency_ms_p95': float(np.percentile(latencies, 95)),
                    'latency_note': 'batch latency includes first forward; not a warmed-up deployment benchmark',
                    'relation_classes': RELATION_NAMES,
                    'protocol': 'pilot 2Hz; geometric passage proxies; scores are uncalibrated',
                    'winner_mode_counts': np.bincount(ade.argmin(-1), minlength=model.config.modes).tolist()})
    result.update({'metric_' + key: value for key, value in scene_values.items()})
    return finite_json(summary), result


def load_checkpoint(path, device='cpu'):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = ModelConfig(**checkpoint['model_config'])
    model = FullWorldModel(checkpoint['model']['codebook'], config).to(device)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    return model, checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--max-val-scenes', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    data, _, provenance = load_data(args.data, model.config, max_val=args.max_val_scenes)
    summary, predictions = evaluate(model, data['val'], args.device, args.batch_size)
    np.savez_compressed(out / 'predictions_val.npz', **predictions)
    (out / 'metrics.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    (out / 'provenance.json').write_text(json.dumps({'checkpoint': str(Path(args.checkpoint).resolve()),
        'input_sha256': provenance['input_sha256'], 'scene_ids': provenance['scene_ids']['val']}, indent=2))
    (out / 'STATUS').write_text('COMPLETED\n')
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
