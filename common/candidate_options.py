"""Dependency-free settings for COET's single SGD candidate direction.

Block-Pion / Pion use the raw gradient as the candidate direction (``sgd``);
adaptive candidate optimizers are intentionally out of scope for this repo.
"""


COET_CANDIDATES = ('sgd',)


def coet_candidate_kwargs(source):
    """Read the SGD candidate's settings into optimizer kwargs.

    ``source`` is either an ``argparse`` namespace (CLI/agent settings) or an
    optimizer parameter-group dict.
    """
    if isinstance(source, dict):
        value = source.get('candidate_weight_decay',
                           source.get('coet_candidate_weight_decay', 0.0))
    else:
        value = getattr(source, 'coet_candidate_weight_decay', 0.0)
    return {'candidate_weight_decay': value}


def validate_candidate_options(candidate, *, candidate_weight_decay=0.0):
    """Validate the fixed SGD candidate (Pion / Block-Pion default)."""
    if candidate != 'sgd':
        raise ValueError('COET candidate must be sgd')
    if candidate_weight_decay:
        raise ValueError('COET candidate_weight_decay requires an adaptive candidate')
