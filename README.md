# PFSSP Transformer

Code, trained models and results for the paper
*End-to-End Machine Learning Applied to the Permutation Flow Shop Scheduling Problem: Use of the Transformer Architecture with Job and Machine Count Generalization*
(J. Šulíček, V. Heinz, Z. Hanzálek).

A Transformer network builds the job order of a permutation flow shop schedule that minimizes the makespan.
Two embedders are compared: a linear one for a fixed number of machines (PFSNET<sub>m=20</sub>) and a
Transformer one that works for any number of machines (PFSNET<sub>gen</sub>).
Each is trained with batch normalization and with layer normalization in the encoder.

## Install

```sh
git lfs install            # weights, data and results are stored with Git Large File Storage
git clone https://github.com/sulicek/pfssp_transformer.git
cd pfssp_transformer
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt   # requirements-linux.txt on Linux
pip install -e .                  # puts src/ on the import path
```

## Reproduction

**1. Tables and figure from the stored results**

```sh
python src/paper_tables.py
```

Writes `tables/*.tex` and `figures/models_neh_gap.pdf` from `src/evaluations/results/`.
The committed `tables/` and `figures/` are the ones in the paper.

**2. Evaluation of the trained models**

```sh
python src/evaluations/evalg.py
```

Runs the four models, their AT variants, NEH and the lower bound on the Taillard and VRF large instances,
the best of 64 sampled schedules per model, and writes `src/evaluations/results/evalg64_{taillard,VRF_large}.pkl`.
Sampling depends on the device, so the makespans can differ slightly from the stored ones on other hardware.

**3. Training**

```sh
python src/train.py --name <run> --model <folder in src/models> --bs <batch size> --epochs <epochs>
```

Settings per model are in [`src/models/README.md`](src/models/README.md). Logs, weights and the network code go to `logs/<run>/`.
`python src/train.py` without arguments is a short test run.

## Repository layout

| Path | Content |
| --- | --- |
| `src/pfs_net.py` | the network and the makespan computation |
| `src/train.py` | training by reinforcement learning (REINFORCE with a greedy baseline) |
| `src/models/` | the four trained models, see its README |
| `src/evaluations/evalg.py` | the evaluation in the paper |
| `src/neh.py` | NEH heuristic, batched with Taillard's acceleration |
| `src/paper_tables.py` | tables and figure of the paper |
| `src/evaluations/data/` | benchmark instances |

## Data

- Taillard instances: E. Taillard, *Benchmarks for basic scheduling problems*, European Journal of Operational Research 64(2), 1993.
- VRF instances: E. Vallada, R. Ruiz, J. M. Framinan, *New hard benchmark for flowshop scheduling problems minimising makespan*, European Journal of Operational Research 240(3), 2015.

## License

MIT, see [LICENSE](LICENSE).
