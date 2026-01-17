# HMM

Hidden Markov Model (HMM) with Forward-Filtering Backward-Sampling (FFBS) algorithm.

## Setup

```bash
uv sync
```

## Usage

```bash
uv run python src/example_hmm.py
```

### Options

| Option | Default | Description |
|--------|---------|-------------|
| `--seed` | 42 | Random seed |
| `--T` | 200 | Number of time steps |
| `--n_iter` | 1000 | Number of Gibbs iterations |
| `--burn_in` | 500 | Burn-in period |
| `--output_dir` | output | Output directory |

### Example

```bash
uv run python src/example_hmm.py --T 500 --n_iter 2000 --burn_in 1000
```

## Output

- `output/states.png` - Observations with true/estimated states
- `output/trace.png` - Parameter trace plots
- `output/posteriors.png` - Posterior distributions

## Documentation

See [docs/hmm.md](docs/hmm.md) for mathematical details of HMM and FFBS algorithm.
