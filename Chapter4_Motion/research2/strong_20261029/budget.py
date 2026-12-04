"""Validation-based budget, with a three-epoch fine-tuning review."""
import json
from pathlib import Path
from pytorch_lightning.callbacks import EarlyStopping
from pytorch_lightning.trainer.states import TrainerFn
from .fetch_maps import write


class ValidationBudget(EarlyStopping):
    def __init__(self, root, stage, seed):
        super().__init__(monitor='val_avgMinFDE6', mode='min', min_delta=.005,
                         patience=3, check_on_train_epoch_end=False)
        self.root, self.stage, self.seed = Path(root), stage, seed

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking or trainer.state.fn != TrainerFn.FITTING:
            return
        super().on_validation_end(trainer, pl_module)
        warm = self.root / 'runs' / f'warm_seed{self.seed}' / 'result.json'
        if self.stage == 'finetune' and trainer.current_epoch >= 2 and warm.exists():
            baseline = json.loads(warm.read_text())['best_avgMinFDE6']
            improved = float(self.best_score) < baseline - .005
            if not improved:
                trainer.should_stop = True
            if trainer.is_global_zero:
                write(self.root / f'budget_review_seed{self.seed}.json', {
                    'completed_epochs': trainer.current_epoch + 1,
                    'warm_FDE': baseline, 'best_finetune_FDE': float(self.best_score),
                    'minimum_improvement_m': .005, 'patience': 3,
                    'improved_over_warm': improved, 'stop_requested': bool(trainer.should_stop),
                    'latest_metrics': {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith('val_')}})
