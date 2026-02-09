# HMM

Hidden Markov Model (HMM) with Forward-Filtering Backward-Sampling (FFBS) algorithm in Julia.

## Setup

```bash
# Install Julia via juliaup
curl -fsSL https://install.julialang.org | sh

# Install dependencies
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Install Jupyter kernel
julia --project=. -e 'using IJulia; IJulia.installkernel("Julia", "--project=$(pwd())")'
```

## Usage

Open the notebook in VSCode or Jupyter:

```bash
notebooks/hmm_example.ipynb
```

## Dependencies

- Distributions.jl
- Plots.jl
- IJulia.jl

## Documentation

- [docs/hmm.md](docs/hmm.md) - HMM and FFBS algorithm
- [docs/viterbi.md](docs/viterbi.md) - Viterbi algorithm (MAP inference)
- [docs/hsmm.md](docs/hsmm.md) - Hidden Semi-Markov Model
- [docs/dtw.md](docs/dtw.md) - Dynamic Time Warping
