"""Equivalence tests for Pion and Block-Pion (Scheme B).

Verifies the trimmed implementation against the documented math rules:

  1. Pion single-step update (Taylor-2 bilateral + RMS scaling);
  2. Block-Pion K=2 block-diagonal generator structure;
  3. B-K1 degenerates to Pion (bit-wise);
  4. RMS scaling formula;
  5. Kaiming-uniform initialization;
  6. multi-step update trajectories (B-K1 == Pion bit-wise, deterministic).
"""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common.bilateral import coet_bilateral_update, _local_block_generators
from common.initialization import initialize_coet_weights


def _kaiming_weight(dtype, mode='normal', seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.empty(64, 64, dtype=dtype)
    if mode == 'normal':
        torch.nn.init.kaiming_normal_(w, a=0, mode='fan_in', nonlinearity='relu', generator=g)
    else:
        torch.nn.init.kaiming_uniform_(w, a=0, mode='fan_in', nonlinearity='relu', generator=g)
    return w


def _random_grad(shape, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, dtype=dtype, generator=g)


def _call(w, g, lr, *, dtype, evaluation, block_method='none', num_blocks=1):
    return coet_bilateral_update(
        w, g, lr, degree=2, rms=True, rms_constant=0.2, eps=1e-12,
        side='both', evaluation=evaluation, block_method=block_method, num_blocks=num_blocks)


def _reference_pion(w, g, lr, c=0.2, eps=1e-12):
    """The documented Pion math: A_out, A_in, D, alpha, tau, Taylor-2.

    Uses the same floating-point ordering as the implementation (wg - wg.T).
    """
    wg = w @ g.T
    a_out = wg - wg.T
    wt_g = w.T @ g
    a_in = wt_g.T - wt_g
    d = a_out @ w + w @ a_in
    alpha = c * math.sqrt(w.numel()) / (d.norm() + eps)
    tau = lr * alpha
    eye_out = torch.eye(w.shape[0], dtype=w.dtype, device=w.device)
    eye_in = torch.eye(w.shape[1], dtype=w.dtype, device=w.device)
    e_out = eye_out + tau * a_out + 0.5 * tau ** 2 * (a_out @ a_out)
    e_in = eye_in + tau * a_in + 0.5 * tau ** 2 * (a_in @ a_in)
    return e_out @ w @ e_in


def test_pion_matches_reference():
    """Item 1: Pion single-step update equals the documented math."""
    for dtype in (torch.float32, torch.float64):
        for ev in ('direct', 'fast'):
            for init in ('normal', 'uniform'):
                w = _kaiming_weight(dtype, init, seed=0)
                g = _random_grad((64, 64), dtype, seed=1)
                got = _call(w, g, 0.003, dtype=dtype, evaluation=ev)
                ref = _reference_pion(w, g, 0.003)
                assert torch.allclose(got, ref, atol=1e-5 if dtype == torch.float32 else 1e-12, rtol=1e-4), \
                    f'Pion mismatch dtype={dtype} ev={ev} init={init}'
    print('test_pion_matches_reference: PASS')


def test_bk2_block_structure():
    """Item 2: Block-Pion K=2 assembles block-diagonal skew generators."""
    w = _kaiming_weight(torch.float32, 'normal', 0)
    g = _random_grad((64, 64), torch.float32, 1)

    a_out, a_in = _local_block_generators(w, g, 2)
    # Off-diagonal blocks are zero.
    assert torch.count_nonzero(a_out[32:, :32]) == 0 and torch.count_nonzero(a_out[:32, 32:]) == 0
    assert torch.count_nonzero(a_in[32:, :32]) == 0 and torch.count_nonzero(a_in[:32, 32:]) == 0
    # Each diagonal block matches the per-block formula.
    for s in (slice(0, 32), slice(32, 64)):
        wk, gk = w[s, s], g[s, s]
        wg = wk @ gk.T
        wt_g = wk.T @ gk
        assert torch.equal(a_out[s, s], wg - wg.T)
        assert torch.equal(a_in[s, s], wt_g.T - wt_g)
        assert torch.allclose(a_out[s, s], -a_out[s, s].T, atol=1e-6)
        assert torch.allclose(a_in[s, s], -a_in[s, s].T, atol=1e-6)
    # A 64x39 rectangular layer must not be blocked (uses the full Pion path).
    wr = torch.randn(64, 39)
    gr = torch.randn(64, 39)
    out_block = coet_bilateral_update(wr, gr, 0.003, degree=2, rms=True, rms_constant=0.2, eps=1e-12,
                                      side='both', evaluation='fast', block_method='b', num_blocks=2)
    out_none = coet_bilateral_update(wr, gr, 0.003, degree=2, rms=True, rms_constant=0.2, eps=1e-12,
                                     side='both', evaluation='fast', block_method='none', num_blocks=1)
    assert torch.equal(out_block, out_none), 'rectangular layer should ignore block_method=b'
    print('test_bk2_block_structure: PASS')


def test_bk1_equals_pion():
    """Item 3: B-K1 (num_blocks=1) degenerates to Pion bit-wise."""
    for dtype in (torch.float32, torch.float64):
        for lr in (0.003, 0.0003):
            for ev in ('direct', 'fast'):
                for init in ('normal', 'uniform'):
                    w = _kaiming_weight(dtype, init, seed=0)
                    g = _random_grad((64, 64), dtype, seed=1)
                    pion = _call(w, g, lr, dtype=dtype, evaluation=ev)
                    bk1 = _call(w, g, lr, dtype=dtype, evaluation=ev, block_method='b', num_blocks=1)
                    assert torch.equal(pion, bk1), f'B-K1 != Pion dtype={dtype} lr={lr} ev={ev} init={init}'
    print('test_bk1_equals_pion: PASS')


def test_rms_scaling():
    """Item 4: RMS scaling alpha = c * sqrt(numel) / (||D||_F + eps), tau = lr * alpha."""
    c, eps, lr = 0.2, 1e-12, 0.003
    w = _kaiming_weight(torch.float64, 'normal', 0)
    g = _random_grad((64, 64), torch.float64, 1)
    wg = w @ g.T
    a_out = wg - wg.T
    wt_g = w.T @ g
    a_in = wt_g.T - wt_g
    d = a_out @ w + w @ a_in
    alpha = c * math.sqrt(w.numel()) / (d.norm() + eps)
    tau = lr * alpha

    # Direct evaluation's first-order term is tau * (A_out W + W A_in).
    # Compare against a manually scaled update to confirm the same tau.
    eye_out = torch.eye(64, dtype=torch.float64)
    eye_in = torch.eye(64, dtype=torch.float64)
    e_out = eye_out + tau * a_out + 0.5 * tau ** 2 * (a_out @ a_out)
    e_in = eye_in + tau * a_in + 0.5 * tau ** 2 * (a_in @ a_in)
    manual = e_out @ w @ e_in

    got = _call(w, g, lr, dtype=torch.float64, evaluation='direct')
    assert torch.allclose(got, manual, atol=1e-12, rtol=1e-12), 'RMS-scaled update mismatch'
    print('test_rms_scaling: PASS')


def test_kaiming_uniform_init():
    """Item 5: Kaiming-uniform initialization with fan_in / relu / a=0 / gain=1."""
    from torch import nn

    net = nn.Module()
    net.actor_mean = nn.Sequential(nn.Linear(39, 64), nn.Linear(64, 64), nn.Linear(64, 4))
    net.critic = nn.Sequential(nn.Linear(39, 64), nn.Linear(64, 64), nn.Linear(64, 1))
    hidden = [('actor_mean.0.weight', net.actor_mean[0].weight),
              ('actor_mean.1.weight', net.actor_mean[1].weight),
              ('critic.0.weight', net.critic[0].weight),
              ('critic.1.weight', net.critic[1].weight)]

    provenance = initialize_coet_weights(hidden, mode='kaiming_uniform', gain=1.0,
                                         init_gain=None, weight_init='orthogonal', image_network=False)
    assert provenance['kaiming_mode'] == 'fan_in'
    assert provenance['kaiming_nonlinearity'] == 'relu'
    assert provenance['kaiming_a'] == 0.0
    for layer in provenance['layers']:
        fan_in = layer['fan_in']
        bound = math.sqrt(6.0 / fan_in)  # a=0, gain=1
        assert abs(layer['uniform_bounds'][0] - -bound) < 1e-6
        assert abs(layer['uniform_bounds'][1] - bound) < 1e-6
        assert layer['post_initialization_gain'] == 1.0
    # The 64x64 weight lies within the fan_in=64 bound.
    w = net.actor_mean[1].weight
    assert float(w.abs().max()) <= math.sqrt(6.0 / 64) + 1e-6
    print('test_kaiming_uniform_init: PASS')


def test_multistep_trajectory():
    """Item 6: multi-step trajectories — B-K1 == Pion bit-wise, deterministic."""
    w_pion = _kaiming_weight(torch.float32, 'uniform', 0)
    w_bk1 = w_pion.clone()
    for i in range(10):
        g = _random_grad((64, 64), torch.float32, seed=i)
        w_pion = _call(w_pion, g, 0.003, dtype=torch.float32, evaluation='fast')
        w_bk1 = _call(w_bk1, g, 0.003, dtype=torch.float32, evaluation='fast', block_method='b', num_blocks=1)
    assert torch.equal(w_pion, w_bk1), 'multi-step B-K1 diverged from Pion'

    # Determinism: two fresh copies of the same seed produce identical trajectories.
    w_a = _kaiming_weight(torch.float32, 'uniform', 3)
    w_b = _kaiming_weight(torch.float32, 'uniform', 3)
    for i in range(10):
        g = _random_grad((64, 64), torch.float32, seed=i + 100)
        w_a = _call(w_a, g, 0.003, dtype=torch.float32, evaluation='fast', block_method='b', num_blocks=2)
        w_b = _call(w_b, g, 0.003, dtype=torch.float32, evaluation='fast', block_method='b', num_blocks=2)
    assert torch.equal(w_a, w_b), 'B-K2 multi-step trajectory is not deterministic'
    print('test_multistep_trajectory: PASS')


if __name__ == '__main__':
    test_pion_matches_reference()
    test_bk2_block_structure()
    test_bk1_equals_pion()
    test_rms_scaling()
    test_kaiming_uniform_init()
    test_multistep_trajectory()
    print('\nAll equivalence tests passed.')
