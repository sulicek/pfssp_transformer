# Models

Each folder holds the network code the model was trained with (`model_impl.py`) and its weights (`model.pkl`).
The folder name is also the loader in `repository.py` (`<name>_model`) and the key of the model in
`src/evaluations/results/*.pkl`.

`<network>_<norm>_rl`

- **network**: `pfsnet20` (linear embedder for 20 machines, instances with fewer machines are padded by `expand_machines`)
  or `pfsnetgen` (Transformer embedder that works for any number of machines).
- **norm**: `bn` batch normalization or `ln` layer normalization in the encoder.
- **rl**: trained by reinforcement learning.

| Folder | Name in the paper | Training (epochs × batches × batch size) |
| --- | --- | --- |
| `pfsnet20_bn_rl` | PFSNET<sub>m=20, BN</sub> | 80 × 2000 × 512 |
| `pfsnet20_ln_rl` | PFSNET<sub>m=20, LN</sub> | 40 × 2000 × 512 |
| `pfsnetgen_bn_rl` | PFSNET<sub>gen, BN</sub> | 42 × 2000 × 256 (80 planned, stopped after 42) |
| `pfsnetgen_ln_rl` | PFSNET<sub>gen, LN</sub> | 40 × 2000 × 256 |

All are trained on random instances with 50 jobs and 20 machines.

The AT variants have no folder of their own:

| Key in the results | Name in the paper | |
| --- | --- | --- |
| `pfsnet20_bn_rl_at` | PFSNET<sub>m=20, AT</sub> | `pfsnet20_bn_rl` weights, batch normalization uses the statistics of the current sequence (`do_eval=False`) |
| `pfsnetgen_bn_rl_at` | PFSNET<sub>gen, AT</sub> | `pfsnetgen_bn_rl` weights, the same |

The four `model_impl.py` files differ because each is a copy of the network at the time the model was trained.
The batch normalization models share the decoder of `pfsnet20_ln_rl`, which is the same.
`src/pfs_net.py` is the same network as `pfsnet20_ln_rl`, the starting point for training new models.
