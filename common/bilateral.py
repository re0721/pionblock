"""Bilateral matrix exponential updates: Pion and Block-Pion (Scheme B).

One- or two-sided rotations with generators frozen at the original weight and
gradient. The supported rotation is the fixed-degree Taylor exponential (Pion).

Two generator constructions are provided:

* ``block_method='none'`` — the original Pion update on the full matrix;
* ``block_method='b'``    — Block-Pion (Scheme B): extract the diagonal blocks
  of W and G first, build a per-block skew generator, and assemble the
  block-diagonal skew matrices before the shared RMS scaling and Taylor-2
  bilateral rotation.
"""

import math
from functools import partial
from numbers import Integral

import torch

from .taylor import TAYLOR_DEGREES, compute_Tx


def resolve_coet_evaluation(evaluation, *, is_coet=True):
    """Choose direct (Taylor series) action by default; fast is the QR-reduced path."""
    if evaluation is None:
        return 'direct' if is_coet else 'fast'
    if evaluation not in ('fast', 'direct'):
        raise ValueError('COET evaluation must be fast or direct')
    if evaluation == 'direct' and not is_coet:
        raise ValueError('--coet-evaluation direct requires --algorithm coet')
    return evaluation


def _validate_step_size(lr, rms_constant, eps):
    if not math.isfinite(lr) or lr < 0:
        raise ValueError('COET learning rate must be finite and non-negative')
    if not math.isfinite(rms_constant) or rms_constant <= 0:
        raise ValueError('COET rms_constant must be finite and positive')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('COET eps must be finite and positive')


def _polynomial_action(w, g, eta, x, *, left, evaluate, generator=None):
    """Apply a polynomial with constant term I using the original W/G generators.

    On a strongly rectangular layer the large generator has range contained
    in span([W, G]) (transposed on the right). Evaluate the same polynomial
    in that subspace, preserving the identity on its complement. This avoids
    allocating the large square factor; it is not scaling and squaring.
    """
    if generator is not None:
        factor = evaluate(eta * generator)
        return factor @ x if left else x @ factor

    z = torch.cat((w, g), dim=1) if left else torch.cat((w.T, g.T), dim=1)
    q, _ = torch.linalg.qr(z, mode='reduced')
    # Project the original W/G to retain dependent-column cancellation.
    if left:
        qw, qg = q.T @ w, q.T @ g
        product = qw @ qg.T
    else:
        wq, gq = w @ q, g @ q
        product = gq.T @ wq
    reduced = eta * (product - product.T)
    factor = evaluate(reduced)
    delta = factor - torch.eye(reduced.shape[0], dtype=w.dtype, device=w.device)
    if left:
        return x + q @ (delta @ (q.T @ x))
    return x + ((x @ q) @ delta) @ q.T


def _generator_action(w, g, x, *, left, generator):
    """Multiply x by the frozen generator; associate products on a large side."""
    if generator is not None:
        return generator @ x if left else x @ generator
    if left:
        return w @ (g.T @ x) - g @ (w.T @ x)
    return (x @ g.T) @ w - (x @ w.T) @ g


def _direct_series(x, first, apply_generator, eta, degree):
    """Apply each Taylor (exp) term directly to x."""
    if degree == 2:
        # The historical Pion T2 used this exact FP ordering.
        return x + eta * first + 0.5 * eta.square() * apply_generator(first)
    term = eta * first
    result = x + term
    for order in range(2, degree + 1):
        term = (eta / order) * apply_generator(term)
        result = result + term
    return result


def _local_block_generators(w, g, num_blocks):
    """Block-Pion (Scheme B): diagonal blocks first, then per-block skew generators.

    For each diagonal block k:  A_out_k = W_k G_k^T - G_k W_k^T and
    A_in_k = G_k^T W_k - W_k^T G_k, assembled into block-diagonal matrices.
    """
    n = w.shape[0]
    if w.shape[0] != w.shape[1]:
        raise ValueError("Expected square matrix")
    if n % num_blocks != 0:
        raise ValueError("Invalid number of blocks")
    size = n // num_blocks
    a_out = torch.zeros_like(w)
    a_in = torch.zeros_like(w)
    for k in range(num_blocks):
        s = slice(k * size, (k + 1) * size)
        wk = w[s, s]
        gk = g[s, s]
        wg = wk @ gk.T
        wt_g = wk.T @ gk
        a_out[s, s] = wg - wg.T
        a_in[s, s] = wt_g.T - wt_g
    return a_out, a_in


@torch.no_grad()
def coet_bilateral_update(weight, gradient, lr, *, degree=2,
                          rms=True, rms_constant=0.2, eps=1e-12, side='both', evaluation=None,
                          block_method='none', num_blocks=1):
    """Apply a finite Taylor-exponential (Pion) rotation on the selected side(s).

    RMS scales the selected first-order direction: A_out W, W A_in, or their
    sum for the bilateral update. Direct evaluation applies Taylor terms to the
    weight; fast evaluation evaluates the same polynomial in the reduced
    [W, G] subspace.
    """
    _validate_step_size(lr, rms_constant, eps)
    if side not in ('both', 'left', 'right'):
        raise ValueError('COET side must be both, left or right')
    if block_method not in ('none', 'b'):
        raise ValueError('COET block method must be none or b')
    if (isinstance(num_blocks, bool) or not isinstance(num_blocks, Integral) or num_blocks < 1):
        raise ValueError('COET num_blocks must be a positive integer')
    evaluation = resolve_coet_evaluation(evaluation)
    if not isinstance(rms, bool):
        raise ValueError('COET rms must be true or false')
    if not isinstance(degree, Integral) or degree not in TAYLOR_DEGREES:
        raise ValueError('COET polynomial degree must be 2, 4, 8, 12 or 18')
    with torch.autocast(device_type=weight.device.type, enabled=False):
        return _bilateral_update(weight, gradient, lr, degree,
                                 rms, rms_constant, eps, side, evaluation,
                                 block_method, num_blocks)


def _bilateral_update(weight, gradient, lr, degree,
                      rms, rms_constant, eps, side, evaluation,
                      block_method='none', num_blocks=1):
    if weight.ndim != 2 or weight.shape != gradient.shape or not weight.numel():
        raise ValueError('COET requires nonempty weight/gradient matrices of equal shape')
    if not weight.is_floating_point() or not gradient.is_floating_point():
        raise ValueError('COET requires real floating-point weights and gradients')
    if gradient.is_sparse:
        raise RuntimeError('COET does not support sparse gradients')
    if lr == 0:
        return weight.clone()
    # Float64 reference stays float64; low precision models compute rotations
    # in float32. The returned dtype always matches the parameter.
    dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    w, g = weight.to(dtype=dtype), gradient.to(dtype=dtype)
    rows, columns = w.shape

    # A_out = W G^T - G W^T; A_in = G^T W - W^T G.
    # Materialize only the small direction for strongly rectangular W.
    use_left = side in ('both', 'left')
    use_right = side in ('both', 'right')
    a_out = a_in = None
    out_w = w_in = tangent = None
    # Block splitting (Scheme B) only applies to square (64x64 hidden) weights;
    # rectangular layers keep the original full COET bilateral update.
    apply_block = block_method == 'b' and rows == columns
    if apply_block:
        # Scheme B: split into diagonal blocks first, then skew generator.
        a_out, a_in = _local_block_generators(w, g, num_blocks)
        if not use_left:
            a_out = None
        if not use_right:
            a_in = None
    else:
        # Original full antisymmetric generator (Pion).
        if use_left:
            if rows <= 2 * columns:
                wg = w @ g.T
                a_out = wg - wg.T
        if use_right:
            if columns <= 2 * rows:
                wt_g = w.T @ g
                a_in = wt_g.T - wt_g
    if use_left:
        out_w = _generator_action(w, g, w, left=True, generator=a_out)
        tangent = out_w
    if use_right:
        w_in = _generator_action(w, g, w, left=False, generator=a_in)
        tangent = w_in if tangent is None else tangent + w_in
    length = tangent.norm()
    stationary = length == 0
    eta = lr * rms_constant * math.sqrt(w.numel()) / (length + eps) if rms else w.new_tensor(lr)
    eta = torch.where(stationary, torch.zeros_like(eta), eta)
    # Freeze the generators at old W/G even when the right factor acts on Q_L W.
    if evaluation == 'direct':
        def apply_factor(x, *, left):
            generator = a_out if left else a_in
            apply_generator = partial(_generator_action, w, g, left=left, generator=generator)
            if x is w:
                first = out_w if left else w_in
            else:
                first = apply_generator(x)
            return _direct_series(x, first, apply_generator, eta, degree)
    else:
        evaluate = partial(compute_Tx, degree=degree)

        def apply_factor(x, *, left):
            return _polynomial_action(w, g, eta, x, left=left, evaluate=evaluate,
                                      generator=a_out if left else a_in)

    result = w
    if use_left:
        result = apply_factor(result, left=True)
    if use_right:
        result = apply_factor(result, left=False)
    # Finite polynomial evaluations can move I, and QR can introduce
    # stationary-direction roundoff.
    result = torch.where(stationary, w, result)
    return result.to(dtype=weight.dtype)
