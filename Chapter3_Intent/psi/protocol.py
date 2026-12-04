"""Pure numerical protocol: soft targets, prior correction and held-out calibration."""
import json
from pathlib import Path
import numpy as np

CLASSES = ['not_cross', 'not_sure', 'cross']


def read(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def save(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    tmp.replace(path)


def softmax(z):
    z = np.asarray(z, dtype=float)
    z = z-z.max(-1, keepdims=True)
    p = np.exp(z)
    return p/p.sum(-1, keepdims=True)


def metrics(target, p, threshold=.5):
    target, p = np.asarray(target), np.asarray(p)
    q, score = target @ [0., .5, 1.], p @ [0., .5, 1.]
    y, pred = q >= .5, score >= threshold
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    div = lambda a, b: a/b if b else 0.
    pos, neg = score[y], score[~y]
    auc = float(((pos[:, None] > neg[None, :])+.5*(pos[:, None] == neg[None, :])).mean()) if len(pos)*len(neg) else None
    return {'n': len(y), 'threshold': float(threshold), 'acc': (tp+tn)/len(y),
            'macro_f1': .5*(div(2*tp, 2*tp+fp+fn)+div(2*tn, 2*tn+fp+fn)),
            'balanced_acc': .5*(div(tp, tp+fn)+div(tn, tn+fp)),
            'positive_f1': div(2*tp, 2*tp+fp+fn), 'auc': auc,
            'vote_soft_ce': float(-(target*np.log(p.clip(1e-7, 1))).sum(1).mean()),
            'vote_brier': float(((p-target)**2).sum(1).mean()),
            'consensus_mse': float(((score-q)**2).mean()),
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn, 'predicted_positive': int(pred.sum()),
            'positive_recall': div(tp, tp+fn), 'negative_recall': div(tn, tn+fp)}


def class_weights(rows, strategy):
    frequency = np.mean([r['intent_distribution'] for r in rows], 0)
    if strategy == 'natural':
        return np.ones(3)
    w = 1/np.sqrt(frequency.clip(1e-6))
    return np.clip(w/w.mean(), .5, 2.)


def calibrate(target, corrected_logits):
    """No development inputs are accepted here; called with calibration split only."""
    target = np.asarray(target)
    assert len(set(target @ [0., .5, 1.] >= .5)) == 2
    temperatures = [.5, .75, 1., 1.25, 1.5, 2., 3.]
    records = [(metrics(target, softmax(corrected_logits/t))['vote_soft_ce'], t) for t in temperatures]
    _, temperature = min(records, key=lambda x: (x[0], abs(x[1]-1)))
    p = softmax(corrected_logits/temperature)
    scores = np.unique(p @ [0., .5, 1.])
    candidates = sorted(set([.5]+[float(x) for x in (scores[:-1]+scores[1:])/2 if .05 <= x <= .95]))
    threshold = max(candidates, key=lambda t: (metrics(target, p, t)['macro_f1'], -abs(t-.5), -t))
    return {'temperature': temperature, 'threshold': threshold, 'temperature_grid': temperatures,
            'temperature_objective': 'minimum soft CE on calibration videos',
            'threshold_objective': 'maximum binary Macro-F1 on calibration videos; ties closest to .5',
            'calibration_metrics': metrics(target, p, threshold)}
