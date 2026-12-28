# BMuon for equivariant interatomic potentials

Structured compression of [Nequix](https://github.com/atomicarchitects/nequix), an E(3)-equivariant
neural network that predicts energies, forces and stresses of materials.

Muon trains Nequix well, but it spreads information over all channels, so channels cannot be removed
afterwards. **BMuon** gives every channel an allocation μ in [0, 1] and constrains the total cost of
the active channels during training. The network learns which channels it needs, and the others can be
removed. This repository extends BMuon to the irreps of an equivariant network and prunes channels
while the model trains.

![Force error against channel cost removed](results/gradual_pruning.png)

## Results

Nequix-MP-1 (708k parameters) trained on MPtrj for 100 epochs. Force MAE in meV/Å on 1,000 held-out
structures, one seed per run. Predicting zero forces gives 163.

| Channel cost removed | 0 % | 80 % | 90 % |
|---|---|---|---|
| Published Nequix-MP-1 (Muon), pruned after training | 32.2 | 229.4 | 212.0 |
| BMuon, pruned after training | 35.5 | 357.2 | 413.6 |
| Muon, pruned during training (magnitude) | | 54.3 | 63.8 |
| BMuon, pruned during training (magnitude) | | 47.8 | 62.8 |
| **BMuon, pruned during training (μ)** | | **44.8** | **49.8** |
| Small uniform model trained from scratch (Muon) | | 73.4 | |

- Pruning after training fails at high compression, with either optimizer. BMuon tolerates 20 % of the
  cost removed (37.0 against 494.7 for Muon), and up to 40 % with a weight decay of 0.01 (49.0).
- Pruning during training works, and ranking channels by μ gives the lowest error at 80 % and 90 %.
- The BMuon runs pruned after training are read at epoch 60. The gradual rows are read during
  training, when that cost is reached. The from-scratch row is read
  at the end of its own training.

**What does not work.** Training a model 1.5 to 3 times wider and pruning it back does not beat a
dense model given the same training cost. The best finished pruned run reaches 31.9 meV/Å (cost 216), while a dense
Nequix-MP-1 trained with Muon for 150 epochs reaches 31.3 (cost 150), and 30.4 for 200 epochs (cost 200). Pruning here is
useful for making a model smaller, not for training a better one of the same size. All finished runs are in
[`results/wide_then_pruned.csv`](results/wide_then_pruned.csv) (errors on the full
validation split; a cost of 1 is one epoch of the dense Nequix-MP-1).

## How it works

1. **Channels.** In each interaction block, one channel is one copy of an irrep between two linear
   maps. `bmuon/channels.py` finds the exact rows and columns that belong to it, and its cost, the
   number of tensor-product paths it feeds.
2. **Optimizer.** `bmuon/optimizer.py` computes the Muon direction, then solves for the allocation μ
   under the cost budget. With a full budget it is exactly Muon. The other parameters use Muon or AdamW.
3. **Pruning.** `bmuon/prune.py` ranks the channels and exports a smaller dense model that gives the
   same outputs as the model with those channels set to zero. Equivariance is preserved because whole
   irreps are removed.

## Installation

```bash
git clone https://github.com/thomas-Turkieh/bmuon_for_equivariant_networks.git
cd bmuon_for_equivariant_networks
pip install -e ".[dev]"
```

Python 3.10 to 3.12. Training on MPtrj needs a GPU and the `kernels` extra (see `pyproject.toml`).

## Usage

Smoke test on a synthetic dataset, on CPU:

```bash
python tests/make_toy_db.py data/toy/toy.aselmdb
python -m bmuon.train configs/toy-bmuon.yml
```

Load the pruned model shipped here (80 % of the channel cost removed, 270k parameters, epoch 74 of 100):

```python
from bmuon.model import load_pruned

model, config = load_pruned("models/nequix-mp-1-pruned-80pct.nqx")
```

Train on MPtrj. Prepare the dataset as described in the
[Nequix repository](https://github.com/atomicarchitects/nequix), then:

```bash
export BMUON_DATA=/path/to/data          # contains mptrj-aselmdb/
python -m bmuon.train configs/gradual-bmuon-mu.yml
```

| Config | Run |
|---|---|
| `nequix-mp-1-muon.yml` | published recipe, Muon |
| `nequix-mp-1-bmuon.yml` | BMuon, no pruning during training |
| `gradual-bmuon-mu.yml` | BMuon, pruned at six epochs up to 90 % |
| `wide-1.5x-pruned.yml` | 1.5 times wider, pruned back to the cost of Nequix-MP-1 |
| `small-*.yml`, `toy-bmuon.yml` | small model for development, smoke test |

Redraw the figure with `python -m experiments.plot_pruning`.

## Repository

```
bmuon/         channels, optimizer, pruning, schedules, training loop
configs/       training recipes
experiments/   accuracy after pruning, inference speed, figure
models/        pruned model
results/       measurements behind the table and the figure
tests/         full budget = Muon, exact export, O(3) equivariance, schedules
```

Run each test file in its own process: `for f in tests/test_*.py; do pytest -q $f; done`

## History

This repository was extracted in December 2026 from a private research repository. The older commits
come from there with their original dates, limited to the files published here.

## Credits

Thomas Turkieh and Octave Koenig. Built on Nequix by Koker, Kotak and Smidt
([paper](https://arxiv.org/abs/2508.16067), [code](https://github.com/atomicarchitects/nequix)), whose
training loop is the starting point of `bmuon/train.py`. MIT license.
