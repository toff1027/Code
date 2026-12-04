"""Isolated two-GPU full-data ablation suite, with resumable independent runs."""
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(sys.argv[1]).resolve()
SUITE = ROOT / 'ablation_20261117'
VARIANTS = ('full', 'no_intent_router', 'no_joint_attention', 'no_consistency_feedback')
SUITE.mkdir(exist_ok=True)
lock = (SUITE / 'suite.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def env(gpu):
    return {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'LD_LIBRARY_PATH': '',
            'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
            'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'PYTHONPATH': f'{SUITE}/src/DONUT:{SUITE}/src'}


def available(gpu):
    output = subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    return int(output.strip()) >= 14000


def call(args, gpu, logfile):
    with logfile.open('a') as log:
        result = subprocess.run([sys.executable, '-u', '-m', *args], env=env(gpu), stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{logfile.name} exited {result.returncode}; inspect log')


def train_args(variant):
    return ['research2.strong_20261029.train', '--root', str(ROOT), '--stage', 'warm',
            '--epochs', '20', '--devices', '1', '--batch-size', '32', '--seed', '17',
            '--ablation', variant, '--run-name', f'ablation_20261117_{variant}_seed17', '--fixed-epochs']


def worker(gpu, variants):
    for variant in variants:
        name = f'ablation_20261117_{variant}_seed17'
        status = SUITE / f'{variant}_status.json'
        try:
            run = ROOT / 'runs' / name
            while not available(gpu):
                write(status, {'state': 'WAITING_GPU', 'gpu': gpu, 'updated_unix': time.time()})
                time.sleep(30)
            if not (run / 'COMPLETED').exists():
                args = train_args(variant)
                last = run / 'checkpoints/last.ckpt'
                if last.exists():
                    args += ['--resume', str(last)]
                write(status, {'state': 'TRAINING', 'gpu': gpu, 'updated_unix': time.time()})
                call(args, gpu, SUITE / f'{variant}_train.log')
            result = json.loads((run / 'result.json').read_text())
            evaluation = SUITE / variant
            if not (evaluation / 'COMPLETED').exists():
                write(status, {'state': 'VALIDATING_BEST', 'gpu': gpu, 'updated_unix': time.time()})
                call(['research2.strong_20261029.evaluate', '--root', str(ROOT), '--checkpoints',
                      result['best_checkpoint'], '--out', str(evaluation)], gpu, SUITE / f'{variant}_evaluate.log')
            write(status, {'state': 'COMPLETED', 'gpu': gpu, 'updated_unix': time.time(),
                           'result': result, 'metrics': json.loads((evaluation / 'metrics.json').read_text())})
        except BaseException as exc:
            write(status, {'state': 'FAILED', 'error': repr(exc), 'updated_unix': time.time()})
            raise


try:
    write(SUITE / 'status.json', {'state': 'SMOKE_TESTS', 'pid': os.getpid(), 'updated_unix': time.time()})
    call(['unittest', 'research2.strong_20261029.ablation.test_ablation', 'research2.strong_20261029.test_model'], 0, SUITE / 'checks.log')
    for variant in VARIANTS:
        if not (SUITE / f'SMOKE_PASSED_{variant}').exists():
            while not available(0):
                time.sleep(30)
            call(train_args(variant) + ['--smoke'], 0, SUITE / f'{variant}_smoke.log')
            (SUITE / f'SMOKE_PASSED_{variant}').write_text('OK\n')
    write(SUITE / 'status.json', {'state': 'TRAINING', 'pid': os.getpid(), 'updated_unix': time.time()})
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        tasks = [executor.submit(worker, 0, ('full', 'no_joint_attention')),
                 executor.submit(worker, 1, ('no_intent_router', 'no_consistency_feedback'))]
        for task in tasks:
            task.result()
    rows = {v: json.loads((SUITE / v / 'metrics.json').read_text()) for v in VARIANTS}
    write(SUITE / 'comparison.json', rows)
    write(SUITE / 'status.json', {'state': 'COMPLETED', 'updated_unix': time.time()})
except BaseException as exc:
    write(SUITE / 'status.json', {'state': 'FAILED', 'error': repr(exc), 'updated_unix': time.time()})
    raise
