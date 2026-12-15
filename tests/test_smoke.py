"""End-to-end smoke tests: short Pion and Block-Pion B-K2 runs.

Runs the actual ``metaworld/train.py`` entry point for a handful of steps and
checks that the config JSON and results PKL are produced without error. These
are not 10M-step experiments; they only verify that the pipeline runs.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

COMMON = ['--algorithm', 'coet', '--set', '1', '--seed', '1', '--repeat_idx', '0',
          '--device', 'cpu', '--learning_rate', '0.003', '--coet_learning_rate', '0.003',
          '--coet_map', 'exp', '--coet_degree', '2', '--coet_side', 'both',
          '--coet_candidate', 'sgd', '--coet_evaluation', 'fast',
          '--coet_init', 'kaiming_uniform', '--coet_init_gain', '1.0',
          '--coet_rms', 'true', '--coet_rms_constant', '0.2', '--coet_rms_eps', '1e-12',
          '--num_steps', '2500', '--change_freq', '1000000',
          '--rollout_num_steps', '2048', '--num_minibatches', '32', '--update_epochs', '10',
          '--eval_freq', '500', '--task_eval_episodes', '2']


def run_train(block_method, num_blocks, tag, outdir):
    cmd = [PY, 'metaworld/train.py', '--experiment_id', tag, '--output', outdir] + COMMON
    if block_method is not None:
        cmd += ['--coet_block_method', block_method, '--coet_num_blocks', str(num_blocks)]
    return subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)


def check_outputs(outdir, tag):
    files = list(Path(outdir).glob(f'data_metaworld_sequence_set1_{tag}_seed1_0.pkl'))
    cfgs = list(Path(outdir).glob(f'config_metaworld_sequence_set1_{tag}_seed1_0.json'))
    assert files, f'missing results PKL for {tag}'
    assert cfgs, f'missing config JSON for {tag}'


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for method, nb, tag in [('none', 1, 'pion_smoke'), ('b', 2, 'bk2_smoke')]:
            outdir = str(Path(tmp) / tag)
            proc = run_train(method, nb, tag, outdir)
            print(f'[{tag}] exit={proc.returncode}')
            if proc.returncode != 0:
                print(proc.stdout[-2000:])
                print(proc.stderr[-2000:])
                raise SystemExit(f'{tag} smoke run failed')
            check_outputs(outdir, tag)
            print(f'[{tag}] OK: config JSON + results PKL produced')
    print('\nAll smoke tests passed.')


if __name__ == '__main__':
    main()
