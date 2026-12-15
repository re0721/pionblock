# Pion-Block

A minimal, self-contained research repository for two hidden-weight optimizers
on continual MetaWorld V3 reinforcement learning:

1. **Pion** — the original bilateral matrix-exponential update.
2. **Block-Pion (Scheme B)** — a block-diagonal variant that first splits a
   square hidden weight into diagonal blocks, builds a per-block skew generator,
   and then applies the same Pion RMS scaling and Taylor-2 bilateral rotation.

The repository is a trimmed version of a larger COET codebase. It keeps the full
PPO training loop, the MetaWorld environment, the task sequences, and the exact
numerical implementations of Pion and Block-Pion, while removing every unrelated
experimental algorithm (Scheme A, Cayley/Polar rotations, OFT, POET, adaptive
candidates, regularizers, interventions, etc.).

---

## 1. Project Overview

| Directory | Purpose |
| --- | --- |
| `common/` | Shared optimizer code: `bilateral.py` (Pion + Block-Pion math), `coet.py` (parameter grouping and the `Coet` optimizer), initialization, Taylor polynomials. |
| `metaworld/` | The MetaWorld V3 PPO training entry point, environment wrapper, task sequences, and metric logging. |
| `experiments/blockpion/` | Config and launcher scripts for the reference B-K2 sweep. |
| `tests/` | Equivalence and smoke tests that pin the Pion / Block-Pion behavior. |

Training uses PPO with **COET on the four hidden weight matrices** and ordinary
**Adam on all other parameters** (biases, output heads, log-std).

---

## 2. Pion

Pion applies a finite Taylor-2 exponential rotation on both sides of each hidden
weight `W`, driven by the gradient `G` (the SGD candidate direction):

```
A_out = W @ G.T - G @ W.T
A_in  = G.T @ W - W.T @ G

D      = A_out @ W + W @ A_in
alpha  = c * sqrt(W.numel()) / (||D||_F + eps)
tau    = lr * alpha

E_out  = I + tau * A_out + 0.5 * tau^2 * A_out^2
E_in   = I + tau * A_in  + 0.5 * tau^2 * A_in^2

W_new  = E_out @ W @ E_in
```

All generators (`A_out`, `A_in`) are frozen at the *pre-update* `W` and `G`.
The default parameters are `c = 0.2`, `eps = 1e-12`, `lr = 0.003`, Taylor degree 2.

`coet_degree` is configurable (`2/4/8/12/18`); degree `2` is the canonical Pion
update. `coet_evaluation` chooses `direct` (apply Taylor terms to the weight) or
`fast` (evaluate the same polynomial in the reduced `[W, G]` subspace); both
compute the same update up to floating-point evaluation order.

---

## 3. Block-Pion (Scheme B)

Scheme B (`--coet_block_method b --coet_num_blocks K`) splits a **square** hidden
weight into `K` diagonal blocks and builds the skew generator *per block*, then
assembles a block-diagonal skew matrix before the shared Pion RMS scaling and
Taylor-2 rotation. For a 64×64 layer with `K = 2`:

```
W1 = W[0:32, 0:32],   W2 = W[32:64, 32:64]
G1 = G[0:32, 0:32],   G2 = G[32:64, 32:64]

A_out_k = W_k @ G_k.T - G_k @ W_k.T
A_in_k  = G_k.T @ W_k - W_k.T @ G_k

A_out = block_diag(A_out_1, A_out_2)
A_in  = block_diag(A_in_1,  A_in_2)
```

The rest is identical to Pion (`D`, `alpha`, `tau`, `E_out`, `E_in`, `W_new`).

Rules preserved from the original implementation:

* Scheme B only splits **square** hidden layers (64×64). Rectangular layers
  (64×39) keep the original full COET bilateral update.
* The off-diagonal blocks of `W` are never zeroed, and no random permutation is
  added.
* `K` is not hard-coded: `K = 1, 2, 4, 8, 16, ...` are supported. `K = 1`
  degenerates to Pion **bit-wise** (see the equivalence tests).

---

## 4. Installation

CPU training on MetaWorld V3.

```bash
pip install -r requirements.txt
```

The pinned versions are the exact environment that produced the reference
B-K2 result (see below). `metaworld==2.0.0` is the *package* version; the *task
API* is V3 (`-v3` environments), which `train.py` records as
`metaworld_api_version=3`. These two version numbers are independent.

---

## 5. Training Commands

All commands run from the repository root.

### Original Pion

```bash
python metaworld/train.py --algorithm coet --set 1 --seed 1 --repeat_idx 0 \
  --experiment_id pion_lr0.003 --device cpu \
  --learning_rate 0.003 --coet_learning_rate 0.003 \
  --coet_map exp --coet_degree 2 --coet_side both \
  --coet_candidate sgd --coet_evaluation fast \
  --coet_init kaiming_uniform --coet_init_gain 1.0 \
  --coet_rms true --coet_rms_constant 0.2 --coet_rms_eps 1e-12 \
  --num_steps 10000000 --change_freq 1000000 \
  --rollout_num_steps 2048 --num_minibatches 32 --update_epochs 10 \
  --eval_freq 25000 --task_eval_episodes 10
```

(Block-Pion with `K = 1` reproduces Pion exactly.)

### Block-Pion B-K2 (reference configuration)

```bash
python metaworld/train.py --algorithm coet --set 1 --seed 1 --repeat_idx 0 \
  --experiment_id blockpion_b_k2_kaiming_uniform_rms_on_lr0.003_set1_seed1 --device cpu \
  --learning_rate 0.003 --coet_learning_rate 0.003 \
  --coet_map exp --coet_degree 2 --coet_side both \
  --coet_candidate sgd --coet_evaluation fast \
  --coet_init kaiming_uniform --coet_init_gain 1.0 \
  --coet_rms true --coet_rms_constant 0.2 --coet_rms_eps 1e-12 \
  --coet_block_method b --coet_num_blocks 2 \
  --num_steps 10000000 --change_freq 1000000 \
  --rollout_num_steps 2048 --num_minibatches 32 --update_epochs 10 \
  --eval_freq 25000 --task_eval_episodes 10
```

### Batch sweep (Set 1-5 × Seed 1-3)

```bash
PYTHON=/path/to/python bash experiments/blockpion/run_sweep.sh
```

This launches the 15 B-K2 experiments defined in
`experiments/blockpion/configs/bk2_sweep.tsv` in parallel. Tune `OMP_NUM_THREADS`
inside the script to your machine.

---

## 6. Reproducing B-K2

The reference B-K2 run (`block_method=b`, `num_blocks=2`, `kaiming_uniform`,
RMS on, `lr=0.003`) achieved **AUC = 6.97375** on `Set1 / Seed1` in the original
COET codebase (where the AUC is the trapezoidal integral of the success rate over
10M steps, normalized to 10M). The exact configuration is reproduced by the
command in Section 5.

![Success rate for Pion and Block-Pion (Scheme B) with block counts K=2/8/16](assets/scheme_b_k2_k8_k16.png)

The `experiment_id` encodes the full configuration:

```
blockpion_b_k2_kaiming_uniform_rms_on_lr0.003_set{1..5}_seed{1..3}
```

Results are written as `data_metaworld_sequence_set{N}_<experiment_id>_seed{M}_0.pkl`
plus a `config_metaworld_sequence_set{N}_<experiment_id>_seed{M}_0.json` containing
the resolved hyperparameters.

---

## 7. Task Sequences

Each set is a fixed sequence of 10 MetaWorld V3 goal-hidden tasks
(`metaworld/sequences.py`). Sets 1-5 are reproduced below:

| Step | Set 1 | Set 2 | Set 3 | Set 4 | Set 5 |
| --- | --- | --- | --- | --- | --- |
| 1 | handle-pull-side | window-close | window-close | plate-slide-back | push |
| 2 | peg-unplug-side | window-open | reach-wall | reach-wall | coffee-button |
| 3 | coffee-push | hand-insert | sweep-into | door-lock | sweep-into |
| 4 | soccer | door-lock | reach | peg-unplug-side | door-close |
| 5 | drawer-close | reach | soccer | push | drawer-close |
| 6 | reach-wall | button-press | coffee-push | button-press | soccer |
| 7 | plate-slide-back | sweep-into | plate-slide-side | plate-slide-back-side | peg-unplug-side |
| 8 | window-open | coffee-button | drawer-close | coffee-push | hand-insert |
| 9 | plate-slide-side | door-close | hand-insert | coffee-button | door-lock |
| 10 | plate-slide-back-side | push | door-close | handle-pull-side | reach |

Tasks switch every `change_freq = 1_000_000` environment steps. The random seed
mapping is `run_seed = seed + repeat_idx`, and within a sequence each task's
environment seed is `base_seed + 100 * task_index`.

---

## 8. Hyperparameters

### Reference B-K2 (and default Pion) configuration

| Parameter | Value |
| --- | --- |
| `coet_block_method` | `b` (`none` for Pion) |
| `coet_num_blocks` | `2` (`1` for Pion) |
| `coet_init` | `kaiming_uniform` |
| `coet_init_gain` | `1.0` |
| `coet_learning_rate` | `0.003` |
| `learning_rate` | `0.003` |
| `coet_rms` | `True` |
| `coet_rms_constant` | `0.2` |
| `coet_rms_eps` | `1e-12` |
| `coet_map` | `exp` |
| `coet_degree` | `2` |
| `coet_evaluation` | `fast` |
| `coet_side` | `both` |
| `coet_candidate` | `sgd` |
| `weight_decay` | `0` |
| `net_width` | `64` |
| `net_activation` | `tanh` |

### PPO / environment

| Parameter | Value | Parameter | Value |
| --- | --- | --- | --- |
| `num_steps` | 10000000 | `gamma` | 0.99 |
| `change_freq` | 1000000 | `gae_lambda` | 0.95 |
| `eval_freq` | 25000 | `clip_coef` | 0.2 |
| `task_eval_episodes` | 10 | `ent_coef` | 0.0 |
| `save_model_freq` | 1000000 | `vf_coef` | 0.5 |
| `rollout_num_steps` | 2048 | `max_grad_norm` | 0.5 |
| `num_minibatches` | 32 | `norm_adv` | True |
| `minibatch_size` | 64 | `clip_vloss` | True |
| `update_epochs` | 10 | `normalize_obs` | straight |
| `num_envs` | 1 | `normalize_rewards` | True |

---

## 9. Project Structure

```
Pion-Block/
├── LICENSE
├── README.md
├── requirements.txt
├── .gitignore
├── common/
│   ├── __init__.py
│   ├── bilateral.py          # Pion + Block-Pion (Scheme B) update math
│   ├── coet.py               # Coet optimizer, parameter grouping, CLI args
│   ├── candidate_options.py  # fixed SGD candidate settings
│   ├── initialization.py     # hidden-weight initializations (kaiming_uniform, ...)
│   ├── taylor.py             # fixed-degree Taylor polynomials (compute_Tx)
│   ├── utils.py              # network building blocks (ScaleLayer, ...)
│   ├── training_progress.py  # training progress logger
│   └── TAYLOR_LICENSE.txt
├── metaworld/
│   ├── agent.py              # PPO agent + COET wiring
│   ├── config.py             # CLI configuration
│   ├── environment.py        # MetaWorld sequence wrapper
│   ├── metrics.py            # metric logging + PKL output
│   ├── policy.py             # actor/critic MLPs
│   ├── sequences.py          # task sequences (sets 1-5)
│   └── train.py              # training entry point
├── experiments/
│   └── blockpion/
│       ├── configs/bk2_sweep.tsv
│       └── run_sweep.sh
└── tests/
    ├── test_equivalence.py   # math equivalence tests
    └── test_smoke.py         # end-to-end smoke tests
```

---

## License

MIT. See [LICENSE](LICENSE). The Taylor polynomial implementation
(`common/taylor.py`) is adapted from PyTorch under its own license
(`common/TAYLOR_LICENSE.txt`).
