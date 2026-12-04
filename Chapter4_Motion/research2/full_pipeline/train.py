"""Audited two-stage training, checkpoint/reload verification and free evaluation."""
import argparse
import json
import os
import platform
import random
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from . import VERSION
from .config import ModelConfig, LossConfig
from .data import load_data, tensor_batch, corrupt_conditions, sha256
from .evaluate import evaluate, finite_json, load_checkpoint
from .model import FullWorldModel


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(finite_json(value), ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def save_checkpoint(path, model, optimizer, config, provenance, completed, rng, history):
    temporary = path.with_suffix('.tmp')
    torch.save({'version': VERSION, 'model': model.state_dict(),
                'model_config': model.config.to_dict(), 'run_config': config,
                'optimizer': optimizer.state_dict(), 'completed': completed.copy(),
                'input_sha256': provenance['input_sha256'], 'history': history,
                'numpy_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, temporary)
    temporary.replace(path)


def run(args, out):
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    config = ModelConfig(hidden=args.hidden, feedback_rounds=args.feedback_rounds)
    weights = LossConfig()
    arrays, book, provenance = load_data(args.data, config, args.max_train_scenes, args.max_val_scenes)
    model = FullWorldModel(torch.tensor(book), config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = np.random.default_rng(args.seed)
    completed, history = {'bc': 0, 'catk': 0}, []
    root = Path(__file__).resolve().parents[2]
    source_files = list(Path(__file__).parent.glob('*.py')) + [root / 'research2/model.py']
    run_config = vars(args).copy() | {'version': VERSION, 'model': config.to_dict(),
        'loss': weights.to_dict(), 'parameter_count': sum(p.numel() for p in model.parameters()),
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
        'device_name': torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith('cuda') else platform.processor() or 'CPU',
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'source_sha256': {str(p.relative_to(root)): sha256(p) for p in source_files},
        'checkpoint_selection': 'last requested fixed epoch; no validation selection',
        'model_scope': 'AV2 pilot trajectory-only geometry, no RGB, HD map, VLM or calibrated safety claims'}
    if args.resume:
        _, state = load_checkpoint(args.resume, args.device)
        if state['model_config'] != config.to_dict():
            raise ValueError('Resume model config mismatch')
        if state['input_sha256'] != provenance['input_sha256']:
            raise ValueError('Resume dataset mismatch')
        for name in ['max_train_scenes', 'max_val_scenes', 'seed', 'batch_size', 'corruption', 'lr']:
            if state['run_config'][name] != getattr(args, name):
                raise ValueError(f'Resume training setting mismatch: {name}')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        completed = state['completed']
        if completed['catk'] and args.epochs_bc != completed['bc']:
            raise ValueError('Cannot return to BC after starting CAT-K')
        if completed['bc'] > args.epochs_bc or completed['catk'] > args.epochs_catk:
            raise ValueError('Resume target epochs precede saved progress')
        history = state['history']
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'].cpu())
        if args.device.startswith('cuda') and state['cuda_rng']:
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
    save_json(out / 'config.json', run_config)
    save_json(out / 'data_provenance.json', provenance)
    start = time.monotonic()
    train = arrays['train']
    for stage, total_epochs in [('bc', args.epochs_bc), ('catk', args.epochs_catk)]:
        for epoch in range(completed[stage], total_epochs):
            model.train()
            order = rng.permutation(len(train['hist']))
            sums, examples = {}, 0
            before = time.monotonic()
            for offset in range(0, len(order), args.batch_size):
                if time.monotonic() - start > args.max_seconds:
                    raise TimeoutError('Training time budget exhausted; checkpoint_last.pt is resumable')
                b = tensor_batch(train, order[offset:offset + args.batch_size], args.device)
                b = corrupt_conditions(b, args.corruption)
                optimizer.zero_grad(set_to_none=True)
                output = model(b, stage=stage, teacher_future=b['future'], teacher_valid=b['valid'], catk=args.catk)
                loss, parts = model.loss(b, output, weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite training loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                count = len(b['hist'])
                for name, value in (parts | {'total': loss, 'gradient_norm': norm}).items():
                    sums[name] = sums.get(name, 0.0) + float(value.detach()) * count
                examples += count
            completed[stage] = epoch + 1
            record = {'stage': stage, 'epoch_in_stage': epoch + 1, 'completed': completed.copy(),
                      'loss': {key: value / examples for key, value in sums.items()},
                      'epoch_seconds': time.monotonic() - before,
                      'run_seconds': time.monotonic() - start}
            history.append(record)
            save_checkpoint(out / 'checkpoint_last.pt', model, optimizer, run_config, provenance, completed, rng, history)
            save_json(out / 'progress.json', record)
            save_json(out / 'history.json', history)
            print(json.dumps(record, allow_nan=False), flush=True)
        save_checkpoint(out / f'checkpoint_{stage}.pt', model, optimizer, run_config, provenance, completed, rng, history)

    save_checkpoint(out / 'checkpoint_last.pt', model, optimizer, run_config, provenance, completed, rng, history)
    # Reload the actual on-disk artifact and compare an independent forward pass.
    model.eval()
    probe = tensor_batch(arrays['val'], slice(0, min(3, len(arrays['val']['hist']))), args.device)
    original = model.predict(probe)
    reloaded, _ = load_checkpoint(out / 'checkpoint_last.pt', args.device)
    restored = reloaded.predict(probe)
    delta = float((original['xy'] - restored['xy']).abs().max())
    torch.testing.assert_close(original['xy'], restored['xy'], rtol=0, atol=0)
    torch.testing.assert_close(original['score_logits'], restored['score_logits'], rtol=0, atol=0)
    summary, predictions = evaluate(reloaded, arrays['val'], args.device, args.eval_batch_size)
    summary.update({'seed': args.seed, 'completed': completed, 'seconds': time.monotonic() - start,
                    'parameter_count': run_config['parameter_count'], 'checkpoint_reload_max_abs_error': delta,
                    'device': args.device, 'device_name': run_config['device_name'],
                    'peak_memory_MiB': torch.cuda.max_memory_allocated() / 2**20 if args.device.startswith('cuda') else None})
    np.savez_compressed(out / 'predictions_val.npz', **predictions)
    save_json(out / 'metrics.json', summary)
    save_json(out / 'verification.json', {'checkpoint_reload_exact': True,
        'checkpoint_reload_max_abs_error': delta, 'finite_prediction': bool(np.isfinite(predictions['xy']).all()),
        'prediction_shape': list(predictions['xy'].shape),
        'probability_sum_max_error': float(np.abs(predictions['probability'].sum(-1) - 1).max()),
        'inference_uses_future': False, 'evaluation': 'fully autonomous rollout; no CAT-K oracle selection'})
    (out / 'STATUS').write_text('COMPLETED\n')
    print(json.dumps(finite_json(summary), ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--epochs-bc', type=int, default=20)
    parser.add_argument('--epochs-catk', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--hidden', type=int, default=64)
    parser.add_argument('--feedback-rounds', type=int, default=1)
    parser.add_argument('--catk', type=int, default=5)
    parser.add_argument('--corruption', type=float, default=0.15)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-train-scenes', type=int, default=0)
    parser.add_argument('--max-val-scenes', type=int, default=0)
    parser.add_argument('--max-seconds', type=int, default=7200)
    parser.add_argument('--resume')
    args = parser.parse_args()
    if min(args.epochs_bc, args.epochs_catk) < 0 or args.epochs_bc + args.epochs_catk < 1:
        parser.error('at least one nonnegative training stage is required')
    if min(args.batch_size, args.eval_batch_size, args.threads, args.catk, args.max_seconds) < 1:
        parser.error('batch sizes, threads, top-k and time budget must be positive')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'STATUS').write_text('RUNNING\n')
    try:
        run(args, out)
    except BaseException:
        (out / 'STATUS').write_text('FAILED\n')
        (out / 'error.txt').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
