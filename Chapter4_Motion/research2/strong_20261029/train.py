"""Full-data warm-up and end-to-end fine tuning with two-GPU accumulation."""
import argparse
import json
import math
import os
import time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.strategies import DDPStrategy
from .model import JointRefiner
from .data import FIELDS, CachedScenes, RawScenes, collate_cached, collate_raw
from .cache import load_backbone, head_inputs
from .fetch_maps import write
from .checkpointing import enable_attention_checkpointing
from .budget import ValidationBudget


def metric_tensors(b, out):
    target = b['future'].transpose(1, 2)
    mask = b['valid'].transpose(1, 2) & b['agents'][:, None]
    error = (out['xy'].float() - target[:, None]).norm(dim=-1)
    # Each actor is weighted equally, then actors are averaged within the scene.
    actor_ade = (error * mask[:, None]).sum(2) / mask.sum(1).clamp_min(1)[:, None]
    ade = (actor_ade * b['agents'][:, None]).sum(-1) / b['agents'].sum(-1)[:, None]
    fde = (error[:, :, -1] * b['agents'][:, None]).sum(-1) / b['agents'].sum(-1)[:, None]
    probability = out['score'].float().softmax(-1)
    winner = fde.argmin(-1)
    row = torch.arange(len(winner), device=winner.device)
    miss = ((error[row, winner, -1] > 2) * b['agents']).sum(-1) / b['agents'].sum(-1)
    return {'avgMinADE6': ade[row, winner], 'avgMinFDE6': fde[row, winner], 'ActorMR6': miss,
            'avgBrierMinFDE6': fde[row, winner] + (1 - probability[row, winner]) ** 2,
            'top1ADE': ade[row, probability.argmax(-1)]}


class StrongSystem(pl.LightningModule):
    def __init__(self, root, stage='warm', epochs=20, hidden=256, layers=6, ablation='full', run_name=None):
        super().__init__()
        self.save_hyperparameters()
        self.head = JointRefiner(hidden, layers, ablation=ablation)
        self.backbone = load_backbone(Path(root) / 'weights/donut.ckpt', 'cpu') if stage == 'finetune' else None
        if self.backbone is not None:
            enable_attention_checkpointing(self.backbone)
            self.backbone.train()

    def forward(self, batch):
        native_loss = None
        if self.backbone is None:
            b = batch
        else:
            pred, pi = self.backbone(batch)
            rows, native_losses = [], []
            offset = 0
            for scene in batch.to_data_list():
                n = len(scene['agent']['category'])
                local_pred = [{key: [v[offset:offset+n] for v in values] for key, values in layer.items()} for layer in pred]
                local_pi = pi[offset:offset+n]
                row = head_inputs(scene, local_pred[-1]['pos'][0], local_pi)
                rows.append({**{k: row[k] for k in FIELDS}, 'id': scene['scenario_id']})
                if self.training:
                    native_losses.append(self.backbone.compute_loss(scene, local_pred, local_pi)['loss'])
                offset += n
            b = collate_cached(rows)
            if native_losses:
                native_loss = torch.stack(native_losses).mean()
        return b, self.head(b), native_loss

    def training_step(self, batch, batch_idx):
        b, out, native = self(batch)
        loss, parts = self.head.loss(b, out)
        if native is not None:
            loss = loss + .1 * native
            parts['native_auxiliary'] = native
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss; no batch silently skipped')
        self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=len(b['hist']), sync_dist=True)
        for k, v in parts.items():
            self.log('train_' + k, v, on_step=False, on_epoch=True, batch_size=len(b['hist']), sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        b, out, _ = self(batch)
        for key, value in metric_tensors(b, out).items():
            self.log('val_' + key, value.mean(), on_step=False, on_epoch=True,
                     batch_size=len(value), sync_dist=True)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.trainer.is_global_zero and batch_idx % 100 == 0:
            write(Path(self.hparams.root) / ('training_progress_' + (self.hparams.run_name or self.hparams.stage) + '.json'),
                  {'epoch': self.current_epoch, 'batch_index': batch_idx,
                   'optimizer_step': self.global_step, 'updated_unix': time.time(),
                   'peak_memory_MiB': torch.cuda.max_memory_allocated() / 2**20})

    def on_before_optimizer_step(self, optimizer):
        # Fail before corrupting weights; never silently skip a failed scene.
        gradients = [(name, p.grad) for name, p in self.named_parameters() if p.grad is not None]
        finite = torch.stack([torch.isfinite(g).all() for _, g in gradients])
        if not finite.all():
            names = [name for (name, _), ok in zip(gradients, finite.tolist()) if not ok]
            raise FloatingPointError(f'Nonfinite gradients in {names[:10]}')

    def configure_optimizers(self):
        groups = [{'params': self.head.parameters(), 'lr': 2e-4 if self.backbone is None else 5e-5}]
        if self.backbone is not None:
            groups.append({'params': self.backbone.parameters(), 'lr': 1e-5})
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        def schedule(epoch):
            if epoch < 2:
                return (epoch + 1) / 2
            return .1 + .9 * .5 * (1 + math.cos(math.pi * (epoch - 2) / max(1, self.hparams.epochs - 3)))
        return {'optimizer': opt, 'lr_scheduler': torch.optim.lr_scheduler.LambdaLR(opt, schedule)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--stage', choices=['warm', 'finetune'], required=True)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--devices', type=int, default=2)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--init')
    ap.add_argument('--resume')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--batch-size', type=int, default=0)
    ap.add_argument('--ablation', choices=['full', 'no_intent_router', 'no_joint_attention', 'no_consistency_feedback'], default='full')
    ap.add_argument('--run-name')
    ap.add_argument('--fixed-epochs', action='store_true', help='Equal epoch budget; no early stopping')
    args = ap.parse_args()
    root = Path(args.root)
    pl.seed_everything(args.seed, workers=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    if args.run_name and (Path(args.run_name).name != args.run_name or args.run_name in ('.', '..')):
        raise ValueError('run-name must be a single directory name')
    if args.ablation != 'full' and args.init:
        raise ValueError('Ablations must train from scratch, or resume their own checkpoint')
    if args.resume:
        hp = torch.load(args.resume, map_location='cpu', weights_only=False)['hyper_parameters']
        if hp.get('ablation', 'full') != args.ablation:
            raise ValueError('Resume ablation mismatch')
    model = StrongSystem(str(root), args.stage, args.epochs, ablation=args.ablation, run_name=args.run_name)
    if args.init and not args.resume:
        checkpoint = torch.load(args.init, map_location='cpu', weights_only=False)
        model.head.load_state_dict({k[5:]: v for k, v in checkpoint['state_dict'].items() if k.startswith('head.')}, strict=True)
    dataset = CachedScenes if args.stage == 'warm' else RawScenes
    collate = collate_cached if args.stage == 'warm' else collate_raw
    batch_size = args.batch_size or (32 if args.stage == 'warm' else 8)
    if 64 % (args.devices * batch_size):
        raise ValueError('Batch must preserve global batch64')
    train = dataset(root, 'train', 8 if args.smoke else 0)
    val = dataset(root, 'val', 8 if args.smoke else 0)
    if not args.smoke and (len(train) != 199908 or len(val) != 24988):
        raise RuntimeError('Full official split guard failed')
    loader = DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=4,
                        collate_fn=collate, pin_memory=True, persistent_workers=True)
    validation = DataLoader(val, batch_size=batch_size, num_workers=4, collate_fn=collate,
                            pin_memory=True, persistent_workers=True)
    out = root / ('smoke_' + args.stage if args.smoke else 'runs') / (args.run_name or (args.stage + f'_seed{args.seed}'))
    out.mkdir(parents=True, exist_ok=True)
    print(f'BATCH_CONFIG stage={args.stage} per_gpu={batch_size} accumulation={64 // (args.devices * batch_size)} global=64', flush=True)
    checkpointer = ModelCheckpoint(dirpath=out / 'checkpoints', filename='epoch{epoch:03d}-fde{val_avgMinFDE6:.4f}',
        monitor='val_avgMinFDE6', mode='min', save_top_k=3, save_last=True, auto_insert_metric_name=False)
    recovery = ModelCheckpoint(dirpath=out / 'recovery', filename='step{step}',
        every_n_train_steps=250, save_top_k=1, save_last=True, save_on_train_epoch_end=False)
    budget = ValidationBudget(root, args.stage, args.seed)
    if args.resume:
        saved = torch.load(args.resume, map_location='cpu', weights_only=False)
        scores = [v['best_model_score'] for v in saved.get('callbacks', {}).values()
                  if isinstance(v, dict) and v.get('monitor') == 'val_avgMinFDE6' and v.get('best_model_score') is not None]
        if scores:
            budget.best_score = min(scores).detach().cpu()
    trainer = pl.Trainer(accelerator='gpu', devices=args.devices, precision='32-true',
        strategy=DDPStrategy(find_unused_parameters=True) if args.devices > 1 else 'auto',
        accumulate_grad_batches=1 if args.smoke else 64 // (args.devices * batch_size),
        max_epochs=1 if args.smoke else args.epochs, min_epochs=1 if args.smoke else 3, gradient_clip_val=1.,
        callbacks=([budget] if not args.fixed_epochs else []) + [checkpointer, recovery, LearningRateMonitor(logging_interval='epoch')],
        logger=CSVLogger(out, name='metrics'), enable_progress_bar=False, log_every_n_steps=1 if args.smoke else 50,
        num_sanity_val_steps=2, check_val_every_n_epoch=1)
    trainer.fit(model, loader, validation, ckpt_path=args.resume)
    trainer.validate(model, validation, ckpt_path='best')
    if trainer.is_global_zero:
        write(out / 'result.json', {'stage': args.stage, 'seed': args.seed,
            'ablation': args.ablation, 'fixed_epochs': args.fixed_epochs,
            'best_checkpoint': checkpointer.best_model_path,
            'best_avgMinFDE6': float(checkpointer.best_model_score),
            'metrics': {k: float(v) for k, v in trainer.callback_metrics.items()},
            'epochs': int(trainer.current_epoch), 'smoke': args.smoke,
            'parameter_count': sum(p.numel() for p in model.parameters()),
            'full_scored_actors': True, 'history_steps': 50, 'future_steps': 60, 'dt': .1})
        (out / 'COMPLETED').write_text('DONE\n')


if __name__ == '__main__':
    main()
