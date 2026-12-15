"""Fixed-degree Taylor matrix exponentials for COET, without scaling/squaring.

The evaluation graphs and coefficients are adapted from PyTorch's internal
``compute_T2``, ``compute_T4``, ``compute_T8``, ``compute_T12`` and ``compute_T18``:
https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/LinearAlgebra.cpp
(source inspected 2026-11-16; accompanying license: TAYLOR_LICENSE.txt).
The factorizations are from Bader, Blanes and Casas (2019), Computing the Matrix
Exponential with an Optimized Taylor Polynomial Approximation.

These helpers are not exported as a fixed-degree PyTorch Python API. This port
uses ordinary torch operations and deliberately omits adaptive degree selection,
input norm scaling, and repeated squaring. In particular, multiplying a COET
generator by its optimizer step size is still performed by the optimizer.

The T8 coefficient x7 uses ``5040 * x3**2`` as in the paper and corrected PyTorch
source. Some older PyTorch releases used a different denominator. T12 and T18
use the published floating-point coefficients, so polynomial identities hold
up to coefficient representation and floating-point evaluation error.
"""

from __future__ import annotations

import operator

import torch


TAYLOR_DEGREES = (2, 4, 8, 12, 18)
TAYLOR_IMPLEMENTATION = "pytorch_compute_Tx_fixed_v1"


# Rows multiply the basis (I, A, A^2, A^3), respectively.
_T12_COEFFICIENTS = (
    (9.0198e-16, 0.46932117595418237389,
     -0.20099424927047284052, -0.04623946134063071740),
    (5.31597895759871264183, 1.19926790417132231573,
     0.01179296240992997031, 0.01108844528519167989),
    (0.18188869982170434744, 0.05502798439925399070,
     0.09351590770535414968, 0.00610700528898058230),
    (-2.0861320e-13, -0.13181061013830184015,
     -0.02027855540589259079, -0.00675951846863086359),
)

# Rows multiply the basis (I, A, A^2, A^3, A^6), respectively.
_T18_COEFFICIENTS = (
    (0.0, -1.00365581030144618291e-01, -8.02924648241156932449e-03,
     -8.92138498045729985177e-04, 0.0),
    (0.0, 3.97849749499645077844e-01, 1.36783778460411720168e+00,
     4.98289622525382669416e-01, -6.37898194594723280150e-04),
    (-1.09676396052962061844e+01, 1.68015813878906206114e+00,
     5.71779846478865511061e-02, -6.98210122488052056106e-03,
     3.34975017086070470649e-05),
    (-9.04316832390810593223e-02, -6.76404519071381882256e-02,
     6.75961301770459654925e-02, 2.95552570429315521194e-02,
     -1.39180257516060693404e-05),
    (0.0, 0.0, -9.23364619367118555360e-02,
     -1.69364939002081722752e-02, -1.40086798182036094347e-05),
)


def _linear_combination(basis, coefficients):
    result = basis[0] * coefficients[0]
    for term, coefficient in zip(basis[1:], coefficients[1:]):
        if coefficient != 0.0:
            result = result + term * coefficient
    return result


def compute_Tx(matrix: torch.Tensor, degree: int) -> torch.Tensor:
    """Evaluate T_degree(matrix) with exactly 1, 2, 3, 4 or 5 matmuls.

    ``degree`` must be an integer in {2, 4, 8, 12, 18}. Inputs must be square
    floating-point or complex matrices, optionally batched. FP32 and FP64 retain
    their dtype even inside an autocast context; FP16/BF16 use FP32 intermediates
    and return the input dtype.
    The input is not modified. No scaling, squaring, matrix-exponential call,
    projection, or convergence-dependent correction is performed.
    """
    if isinstance(degree, bool):
        raise ValueError(f"Taylor degree must be one of {TAYLOR_DEGREES}, got {degree!r}")
    try:
        degree = operator.index(degree)
    except TypeError as exc:
        raise ValueError(
            f"Taylor degree must be one of {TAYLOR_DEGREES}, got {degree!r}"
        ) from exc
    if degree not in TAYLOR_DEGREES:
        raise ValueError(f"Taylor degree must be one of {TAYLOR_DEGREES}, got {degree!r}")
    if not isinstance(matrix, torch.Tensor):
        raise TypeError("compute_Tx expects a torch.Tensor")
    if matrix.ndim < 2 or matrix.shape[-2] != matrix.shape[-1]:
        raise ValueError("compute_Tx expects square matrices in the last two dimensions")
    supported_dtypes = (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
        torch.complex64, torch.complex128,
    )
    if matrix.dtype not in supported_dtypes:
        raise TypeError("compute_Tx expects a floating-point or complex tensor")

    original_dtype = matrix.dtype
    with torch.autocast(device_type=matrix.device.type, enabled=False):
        a = matrix.float() if matrix.dtype in (torch.float16, torch.bfloat16) else matrix
        return _compute_fixed_polynomial(a, degree).to(dtype=original_dtype)


def _compute_fixed_polynomial(a: torch.Tensor, degree: int) -> torch.Tensor:
    identity = torch.eye(a.shape[-1], dtype=a.dtype, device=a.device)
    a2 = a @ a

    if degree == 2:
        result = identity + a + 0.5 * a2
    elif degree == 4:
        result = identity + a + a2 @ (0.5 * identity + a / 6.0 + a2 / 24.0)
    elif degree == 8:
        sqrt_177 = 0.1330413469565007072504e+2
        x3 = 2.0 / 3.0
        x1 = x3 * ((1.0 + sqrt_177) / 88.0)
        x2 = x3 * ((1.0 + sqrt_177) / 352.0)
        x4 = (-271.0 + 29.0 * sqrt_177) / (315.0 * x3)
        x5 = (-11.0 + 11.0 * sqrt_177) / (1260.0 * x3)
        x6 = (-99.0 + 11.0 * sqrt_177) / (5040.0 * x3)
        x7 = (89.0 - sqrt_177) / (5040.0 * x3 * x3)
        y2 = (857.0 - 58.0 * sqrt_177) / 630.0
        a4 = a2 @ (x1 * a + x2 * a2)
        a8 = (x3 * a2 + a4) @ (x4 * identity + x5 * a + x6 * a2 + x7 * a4)
        result = identity + a + y2 * a2 + a8
    elif degree == 12:
        a3 = a @ a2
        b0, b1, b2, b3 = (
            _linear_combination((identity, a, a2, a3), row)
            for row in _T12_COEFFICIENTS
        )
        a6 = b2 + b3 @ b3
        result = b0 + (b1 + a6) @ a6
    else:  # degree == 18
        a3 = a @ a2
        a6 = a3 @ a3
        b0, b1, b2, b3, b4 = (
            _linear_combination((identity, a, a2, a3, a6), row)
            for row in _T18_COEFFICIENTS
        )
        a9 = b3 + b0 @ b4
        result = b1 + (b2 + a9) @ a9

    return result
