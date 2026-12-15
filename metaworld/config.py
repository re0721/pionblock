"""Configuration for a single MetaWorld sequence."""
import argparse
import re
from pathlib import Path

from common.coet import add_coet_arguments, resolve_coet_evaluation
from sequences import RPO10_SEQ


def boolean(value):
    if isinstance(value, bool):
        return value
    values = {'true': True, 'yes': True, '1': True, 'false': False, 'no': False, '0': False}
    if value.lower() not in values:
        raise argparse.ArgumentTypeError('Expected true or false')
    return values[value.lower()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train continuous-control PPO or COET (Pion / Block-Pion) on a MetaWorld V3 task sequence.')
    def option(name, **kw):
        spellings = sorted({'--' + name, '--' + name.replace('_', '-')})
        return parser.add_argument(*spellings, dest=name, **kw)
    def flag(name, default=False):
        option(name, type=boolean, nargs='?', const=True, default=default)

    option('set', type=int, choices=range(1, len(RPO10_SEQ) + 1),
           help='One of the fixed ten-task sequences. Default 1.')
    option('env', help='Explicit sequence name, e.g. metaworld_sequence_set1.')
    option('seed', type=int, default=1)
    option('repeat_idx', type=int, default=0, help='Offset added to the seed as in the original launcher.')
    option('algorithm', default='base', choices=('base', 'coet'))
    parser.add_argument('--output', '--save-path', '--save_path', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'results' / 'metaworld')
    option('experiment_id')
    option('experiment_label')
    option('device', default='cpu', choices=('cpu', 'cuda'))
    option('num_steps', type=int, default=10_000_000)
    option('change_freq', type=int, default=1_000_000)
    option('save_freq', type=int, default=25_000)
    option('eval_freq', type=int, help='Defaults to the metrics interval. Use 0 to disable evaluation.')
    option('task_eval_episodes', type=int, default=10)
    option('save_model_freq', type=int, default=-1)
    option('log_interval_seconds', type=float, default=60.)
    flag('export_csv')
    flag('test_run')
    option('learning_rate', type=float, default=3e-4)
    for key, value in dict(rollout_num_steps=2048, num_minibatches=32, update_epochs=10,
                           net_width=64).items():
        option(key, type=int, default=value)
    option('minibatch_size', type=int, help='When specified, must divide the requested rollout into the requested minibatches.')
    for key, value in dict(gamma=.99, gae_lambda=.95, clip_coef=.2, ent_coef=0.,
                           vf_coef=.5, max_grad_norm=.5, target_kl=None, init_gain=None,
                           input_scale=1., weight_decay=None).items():
        option(key, type=float, default=value)
    for name in ('norm_adv', 'clip_vloss'):
        flag(name, True)
    flag('learnable_input_scale')
    option('weight_init', choices=('orthogonal', 'xavier'), default='orthogonal')
    option('net_activation', default='tanh')
    add_coet_arguments(parser)
    args = parser.parse_args(argv)
    if args.coet_side != 'both' and args.algorithm != 'coet':
        parser.error('--coet-side requires --algorithm coet')
    try:
        args.coet_evaluation = resolve_coet_evaluation(args.coet_evaluation, is_coet=args.algorithm == 'coet')
    except ValueError as exc:
        parser.error(str(exc))
    if args.env:
        match = re.fullmatch(r'metaworld_sequence_set(\d+)', args.env)
        if not match or int(match[1]) not in range(1, len(RPO10_SEQ)+1):
            parser.error('--env must name an existing MetaWorld sequence')
        if args.set is not None and args.set != int(match[1]):
            parser.error('--set and --env select different task sequences')
        args.set = int(match[1])
    args.set = args.set or 1
    args.env = f'metaworld_sequence_set{args.set}'
    if args.test_run:
        args.num_steps, args.save_freq = 10_000, 2_000
    if args.eval_freq is None:
        args.eval_freq = args.save_freq
    if any(getattr(args, n) < 1 for n in ('num_steps','change_freq','save_freq','rollout_num_steps',
                                            'task_eval_episodes','num_minibatches','update_epochs')):
        parser.error('Training and evaluation counts must be positive')
    if args.rollout_num_steps % args.num_minibatches:
        parser.error('--rollout-num-steps must be divisible by --num-minibatches')
    size = args.rollout_num_steps // args.num_minibatches
    if args.minibatch_size not in (None, size):
        parser.error('--minibatch-size must match rollout / minibatches')
    args.minibatch_size = size
    if args.weight_decay is None:
        args.weight_decay = 0.
    if args.experiment_id and not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]*', args.experiment_id):
        parser.error('--experiment-id must be a filename-safe identifier')
    return args
