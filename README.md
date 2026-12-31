# QuadriFy · Pure RoPE at twice the training depth

Does rotary attention alone extrapolate on synthetic cross-serial bracket sequences?
This experiment separates pure RoPE from the learned absolute embedding in the
[original QuadriFy notebook](https://github.com/rbajaj5/QuadriFy/blob/34aab81f58f8ee73108733de3d08679552e79236/v1.ipynb).
The original run called `rope` is called `rope_abs` here.

## Fresh pure-RoPE results

**29.80% mean closing-token accuracy** at depth 10. All three seeds reached 5,000/5,000 correct on depth-5 validation after 125 updates. Epoch 1 therefore wins the original first-best rule even if later epochs tie. The following numbers measure that selected checkpoint. No epoch-20 accuracy is inferred.

| Seed | Correct closings / 20,000 | Accuracy | All ten correct / 2,000 |
|---:|---:|---:|---:|
| 42 | 5,989 | 29.945% | 0 |
| 123 | 6,235 | 31.175% | 0 |
| 456 | 5,657 | 28.285% | 0 |

The sample standard deviation across seeds is 1.45 percentage points. The initial two-thread pilot was interrupted after all three validation scores reached 1.0. The published runs started over with one CPU thread each. They used PyTorch 2.9.1+cpu and NumPy 2.3.5.

### The errors have a five-position shift

For closing positions 1–5, predictions matched the **type of openings 6–10** in 28,767 of 30,000 decisions (95.89%). They matched the correct openings 1–5 in 1,457 (4.86%). Among 29,131 decisions where those two candidates differed, 27,899 matched the shifted candidate and 589 matched the correct one. The other 643 matched neither.

![Opening agreement matrix with a strong band five positions to the right of the correct diagonal](alignment.svg)

At training depth the matching opener is five token positions before the closing token. At test depth it is ten positions before it. The first five predictions are consistent with retaining the trained distance. This is a post hoc behavioral diagnostic. It cannot identify the responsible heads or show that the network literally attends at that offset.

### Audit in minutes

See [Grok audit questions](GROK.md). Each JSON file records selection history, configuration details, parameter and split digests. Each corresponding BIN file is 2,000 rows × 10 columns of unsigned one-byte token IDs in row-major order. The three pure-RoPE NPZ files store the selected state dictionaries as numeric arrays. No pickle loading is needed.

```sh
sha256sum -c SHA256SUMS
python audit.py             # reconstruct data and recompute metrics with NumPy
python offset.py            # count matches, controlling for repeated types
python figure.py            # rebuild the descriptive plot
OMP_NUM_THREADS=1 python replay.py  # reload all three pure models and compare every decision
```

The [archived 35-pair sweep](https://github.com/rbajaj5/QuadriFy/blob/34aab81f58f8ee73108733de3d08679552e79236/v1.json) reported 93.97% for ALiBi, 83.195% for QuadriFy and 19.33% for the hybrid. The new pure model omits the position table at construction so initial trainable weights match ALiBi. The archive's separate training wrapper instantiates the hybrid before discarding the table, consuming different random draws. A difference from a historical run cannot isolate the causal effect of the table.


## Protocol

- Generate 8,000 training and 1,000 validation strings at depth 5, then 2,000 test strings at depth 10. Sample 35 bracket types uniformly with replacement. Each sequence opens all brackets, then closes them **in opening order**. No outside data.
- Use width 256, four heads, two pre-norm decoder blocks, a 1,024-unit GELU MLP, dropout 0.1 and a 72-token vocabulary including BOS and PAD. Pure RoPE rotates Q and K in both layers, with base 10,000 and split-half rotation. It has no learned positional table or attention bias.
- Train in FP32 with AdamW, initial learning rate 0.0003, weight decay 0.01, gradient clipping at norm 1, batch size 64, and a 20-epoch cosine schedule. Evaluate each epoch. Keep the **first** maximum depth-5 validation accuracy. Once all 5,000 validation targets are correct, the strict-improvement rule cannot choose another epoch. Stop there or at epoch 20. Set `FULL_TRAJECTORY=1` to also measure epoch 20 after an earlier perfect score.
- Score the selected model on all 20,000 closing tokens per seed. Teacher forcing supplies the correct prefix. The secondary all-correct metric counts strings with all ten decisions correct. No test scores enter checkpoint selection. A validation score of 100% says nothing about performance at depth 10.
- Seeds 42, 123 and 456 are paired by data. Pure RoPE and ALiBi also have identical initial trainable tensors per seed. The hybrid allocates 131,072 additional parameters, changing the subsequent RNG stream. It is a historical control, not a weight-matched intervention.

## Run

Use Python 3.12 and the CPU build of PyTorch 2.9.1. Review [model.py](model.py) and [train.py](train.py) first.

```sh
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python check_protocol.py
for method in rope alibi rope_abs; do
  for seed in 42 123 456; do
    python train.py "$method" "$seed" --out rerun
  done
done
```

Use a new output directory. To keep the selected model states, set `CHECKPOINTS` to an existing directory. Timing, platform and library versions can change floating-point results. No test-time fitting is performed.
