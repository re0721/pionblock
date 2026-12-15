"""COET (Pion / Block-Pion) on hidden weight matrices and ordinary Adam elsewhere."""

import argparse
import math
from numbers import Integral, Real

import torch
from torch import nn
from torch.optim import Optimizer

from .bilateral import coet_bilateral_update, resolve_coet_evaluation
from .candidate_options import (COET_CANDIDATES, coet_candidate_kwargs,
                                validate_candidate_options)
from .initialization import COET_INITIALIZATIONS, initialize_coet_weights
from .taylor import TAYLOR_DEGREES


COET_SIDES = ('both', 'left', 'right')
COET_EVALUATIONS = ('fast', 'direct')


def coet_identity_fields(settings):
    """Omit historical defaults so older run IDs remain reproducible."""
    return {key: value for key, value in settings.items()
            if (key, value) not in (('coet_side', 'both'), ('coet_evaluation', 'fast'),
                                    ('coet_block_method', 'none'), ('coet_num_blocks', 1))}


def _finite_scalar(value, name, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
        qualifier = 'positive' if positive else 'non-negative'
        raise ValueError(f'{name} must be a finite {qualifier} scalar')


def _validate_rms(rms, rms_constant, rms_eps):
    if not isinstance(rms, bool):
        raise ValueError('COET rms must be a boolean')
    _finite_scalar(rms_constant, 'COET RMS constant', positive=True)
    _finite_scalar(rms_eps, 'COET RMS epsilon', positive=True)
    if not rms and (rms_constant != 0.2 or rms_eps != 1e-12):
        raise ValueError('Custom COET RMS constant/epsilon require rms=True')


def named_hidden_weights(network, *, output_heads=None):
    """Select hidden linear and convolution weights once, excluding both output heads."""
    if output_heads is None:
        output_heads = [getattr(getattr(network, name, None), 'linear_output', None)
                        for name in ('actor_mean', 'critic')]
    output_heads = tuple(output_heads)
    if len(output_heads) != 2 or not all(isinstance(head, nn.Linear) for head in output_heads):
        raise ValueError('Specify the policy and value output Linear modules')
    parameters = {id(p) for p in network.parameters()}
    excluded = {id(head.weight) for head in output_heads}
    if not excluded.issubset(parameters):
        raise ValueError('Both output heads must belong to the network')
    result = []
    for name, module in network.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)) and module.weight.requires_grad:
            if id(module.weight) not in excluded:
                result.append((f'{name}.weight', module.weight))
                excluded.add(id(module.weight))
    return result


def resolve_rotation_options(orthogonal_map, degree):
    """Resolve the fixed Taylor-exponential (Pion) rotation and its degree."""
    if orthogonal_map != 'exp':
        raise ValueError('Only coet_map=exp (Taylor exponential / Pion) is supported')
    if degree is None:
        degree = 2
    if not isinstance(degree, Integral) or degree not in TAYLOR_DEGREES:
        raise ValueError('COET degree must be 2, 4, 8, 12 or 18')
    return degree


class Coet(Optimizer):
    """One optimizer with constrained hidden weights and independent Adam groups."""

    def _validate_group(self, group):
        if group['side'] not in COET_SIDES:
            raise ValueError('COET side must be both, left or right')
        if group['evaluation'] not in COET_EVALUATIONS:
            raise ValueError('COET evaluation must be fast or direct')
        resolve_rotation_options(group['orthogonal_map'], group['degree'])
        validate_candidate_options(group['candidate'], **coet_candidate_kwargs(group))
        _validate_rms(group['rms'], group['rms_constant'], group['rms_eps'])
        if group['block_method'] not in ('none', 'b'):
            raise ValueError('COET block method must be none or b')
        if (isinstance(group['num_blocks'], bool) or not isinstance(group['num_blocks'], Integral)
                or group['num_blocks'] < 1):
            raise ValueError('COET num_blocks must be a positive integer')
        if group['block_method'] == 'b':
            # Block-Pion (Scheme B) requires exp Taylor-2, bilateral SGD, and RMS.
            if group['degree'] != 2:
                raise ValueError('Block method requires coet_degree=2')
            if group['candidate'] != 'sgd':
                raise ValueError('Block method requires coet_candidate=sgd')
            if group['side'] != 'both':
                raise ValueError('Block method requires coet_side=both')
            if not group['rms']:
                raise ValueError('Block method requires coet_rms=true')
        for key in ('lr', 'initial_lr'):
            _finite_scalar(group[key], 'COET ' + key)
        if group['update'] not in ('coet', 'adam'):
            raise ValueError('Unknown parameter group role')
        if len(group['betas']) != 2:
            raise ValueError('Adam requires two betas')
        for beta in group['betas']:
            _finite_scalar(beta, 'Adam beta')
            if beta >= 1:
                raise ValueError('Adam betas must be in [0, 1)')
        _finite_scalar(group['adam_eps'], 'Adam epsilon', positive=True)
        for parameter in group['params']:
            if parameter.layout != torch.strided or not parameter.is_floating_point():
                raise ValueError('COET requires dense real floating-point parameters')
            if group['update'] == 'coet' and (parameter.ndim < 2 or not parameter.numel()):
                raise ValueError('COET groups require nonempty matrix or convolution parameters')

    def load_state_dict(self, state_dict):
        for saved, current in zip(state_dict['param_groups'], self.param_groups):
            if saved.get('side', 'both') != current['side']:
                raise ValueError(f"Checkpoint differs in side, expected {current['side']!r}")
            if saved.get('evaluation', 'fast') != current['evaluation']:
                raise ValueError(f"Checkpoint differs in evaluation, expected {current['evaluation']!r}")
            if saved.get('block_method', 'none') != current['block_method']:
                raise ValueError(f"Checkpoint differs in block_method, expected {current['block_method']!r}")
            if saved.get('num_blocks', 1) != current['num_blocks']:
                raise ValueError(f"Checkpoint differs in num_blocks, expected {current['num_blocks']!r}")
            for key in ('update', 'param_names', 'orthogonal_map', 'degree',
                        'rms', 'rms_constant', 'rms_eps', 'candidate'):
                if saved[key] != current[key]:
                    raise ValueError(f'Checkpoint differs in {key}, expected {current[key]!r}')
        result = super().load_state_dict(state_dict)
        for group in self.param_groups:
            group.setdefault('side', 'both')  # Checkpoints saved before single-sided COET.
            group.setdefault('evaluation', 'fast')
            group.setdefault('block_method', 'none')  # Old checkpoints lack block params.
            group.setdefault('num_blocks', 1)
            self._validate_group(group)
        return result

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            self._validate_group(group)
            for parameter in group['params']:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.layout != torch.strided:
                    raise RuntimeError('COET does not support sparse gradients')
                state = self.state[parameter]
                if not state:
                    state['step'] = torch.zeros((), dtype=torch.float32)
                    if group['update'] == 'adam':
                        state['exp_avg'] = torch.zeros_like(parameter)
                        state['exp_avg_sq'] = torch.zeros_like(parameter)
                state['step'].add_(1)
                if group['update'] == 'coet':
                    # SGD candidate: the direction is the raw gradient.
                    direction = gradient
                    matrix = parameter.reshape(parameter.shape[0], -1)
                    matrix_direction = direction.reshape(parameter.shape[0], -1)
                    # Block splitting only applies to square (64x64 hidden) weights;
                    # rectangular layers keep the original full COET update.
                    if group['block_method'] == 'b' and matrix.shape[0] == matrix.shape[1]:
                        block_method, num_blocks = group['block_method'], group['num_blocks']
                    else:
                        block_method, num_blocks = 'none', 1
                    updated = coet_bilateral_update(
                        matrix, matrix_direction, group['lr'],
                        degree=group['degree'],
                        rms=group['rms'], rms_constant=group['rms_constant'],
                        eps=group['rms_eps'], side=group['side'], evaluation=group['evaluation'],
                        block_method=block_method, num_blocks=num_blocks)
                    parameter.copy_(updated.reshape_as(parameter))
                else:
                    beta1, beta2 = group['betas']
                    first, second = state['exp_avg'], state['exp_avg_sq']
                    first.lerp_(gradient, 1 - beta1)
                    second.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                    step = state['step'].item()
                    denominator = (second.sqrt() / math.sqrt(1 - beta2 ** step)).add_(group['adam_eps'])
                    parameter.addcdiv_(first, denominator, value=-group['lr'] / (1 - beta1 ** step))
        return loss


def build_coet_optimizer(network, lr, coet_lr=None, *, orthogonal_map='exp', degree=None, side='both',
                         evaluation=None, adam_eps=1e-5, betas=(0.9, 0.999),
                         candidate='sgd', rms=True, rms_constant=0.2, rms_eps=1e-12,
                         candidate_weight_decay=0.0, output_heads=None,
                         block_method='none', num_blocks=1):
    """Use COET for unique hidden Linear/Conv2d weights; Adam for all others."""
    coet_lr = lr if coet_lr is None else coet_lr
    hidden = named_hidden_weights(network, output_heads=output_heads)
    if not hidden:
        raise ValueError('No hidden Linear/Conv2d weights were found for COET')
    hidden_ids = {id(parameter) for _, parameter in hidden}
    other = [(name, parameter) for name, parameter in network.named_parameters()
             if parameter.requires_grad and id(parameter) not in hidden_ids]
    groups = [dict(params=[parameter for _, parameter in hidden],
                   param_names=[name for name, _ in hidden], update='coet',
                   lr=coet_lr, initial_lr=coet_lr)]
    if other:
        groups.append(dict(params=[parameter for _, parameter in other],
                           param_names=[name for name, _ in other], update='adam',
                           lr=lr, initial_lr=lr))
    degree = resolve_rotation_options(orthogonal_map, degree)
    evaluation = resolve_coet_evaluation(evaluation)
    defaults = dict(orthogonal_map=orthogonal_map, degree=degree, side=side, evaluation=evaluation,
                    rms=rms, rms_constant=rms_constant, rms_eps=rms_eps,
                    candidate=candidate, adam_eps=adam_eps, betas=betas,
                    candidate_weight_decay=candidate_weight_decay,
                    block_method=block_method, num_blocks=num_blocks)
    optimizer = Coet(groups, defaults)
    for group in optimizer.param_groups:
        optimizer._validate_group(group)
    # Print the parameter grouping once, at initialization time only.
    print('=== COET parameter groups ===')
    for group in optimizer.param_groups:
        update = group['update']
        bm, nb = group.get('block_method', 'none'), group.get('num_blocks', 1)
        for name, parameter in zip(group['param_names'], group['params']):
            shape = tuple(parameter.shape)
            is_blocked = (update == 'coet' and bm == 'b'
                          and len(shape) == 2 and shape[0] == shape[1])
            block_info = f'block_method={bm} num_blocks={nb}' if is_blocked else 'block_method=none'
            print(f'  {name:36s} shape={str(shape):22s} update={update:5s} '
                  f'lr={group["lr"]:<8} {block_info}')
    return optimizer


def _boolean(value):
    text = str(value).lower()
    if text in ('true', '1', 'yes'):
        return True
    if text in ('false', '0', 'no'):
        return False
    raise argparse.ArgumentTypeError('expected true or false')


def add_coet_arguments(parser):
    group = parser.add_argument_group('COET')
    group.add_argument('--coet-map', '--coet_map', choices=('exp',), default='exp',
                       help='Rotation map: exp (Taylor exponential / Pion).')
    group.add_argument('--coet-evaluation', '--coet_evaluation', choices=COET_EVALUATIONS,
                       help='Default: direct (Taylor series); fast is the QR-reduced polynomial.')
    group.add_argument('--coet-side', '--coet_side', choices=COET_SIDES, default='both',
                       help='Rotate both sides, only the left side, or only the right side of hidden weights')
    group.add_argument('--coet-degree', '--coet_degree', type=int, choices=sorted(TAYLOR_DEGREES),
                       help='Taylor polynomial degree (defaults to 2)')
    group.add_argument('--coet-learning-rate', '--coet_learning_rate', '--coet-lr', '--coet_lr',
                       type=float, help='Hidden matrix learning rate (defaults to the benchmark Adam learning rate)')
    group.add_argument('--coet-rms', '--coet_rms', nargs='?', const=True, default=True, type=_boolean)
    group.add_argument('--no-coet-rms', dest='coet_rms', action='store_false')
    group.add_argument('--coet-rms-constant', '--coet_rms_constant', type=float, default=0.2)
    group.add_argument('--coet-rms-eps', '--coet_rms_eps', type=float, default=1e-12)
    group.add_argument('--coet-init', '--coet_init', choices=COET_INITIALIZATIONS, default='benchmark')
    group.add_argument('--coet-init-gain', '--coet_init_gain', type=float)
    group.add_argument('--coet-init-std', '--coet_init_std', type=float, default=0.02)
    group.add_argument('--coet-candidate', '--coet_candidate', choices=COET_CANDIDATES, default='sgd')
    group.add_argument('--coet-candidate-weight-decay', '--coet_candidate_weight_decay', type=float, default=0.)
    group.add_argument('--coet-block-method', '--coet_block_method', choices=('none', 'b'),
                       default='none', help='Block generator method: none (Pion) or b (Block-Pion, Scheme B)')
    group.add_argument('--coet-num-blocks', '--coet_num_blocks', type=int, default=1,
                       help='Number of diagonal blocks (1=full matrix, 2=two 32x32, 4=four 16x16, ...)')


def optimizer_from_args(network, args, *, lr, adam_eps=1e-5, betas=(0.9, 0.999), output_heads=None):
    return build_coet_optimizer(network, lr, coet_lr=args.coet_learning_rate,
                                orthogonal_map=args.coet_map, degree=args.coet_degree,
                                side=getattr(args, 'coet_side', 'both'),
                                evaluation=getattr(args, 'coet_evaluation', None),
                                rms=args.coet_rms, rms_constant=args.coet_rms_constant,
                                rms_eps=args.coet_rms_eps, candidate=args.coet_candidate,
                                adam_eps=adam_eps, betas=betas, output_heads=output_heads,
                                block_method=getattr(args, 'coet_block_method', 'none'),
                                num_blocks=getattr(args, 'coet_num_blocks', 1),
                                **coet_candidate_kwargs(args))
