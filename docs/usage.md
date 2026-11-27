# Usage guide

Run all commands from the repository root.

## Installation notes

Python 3.11 is used for validation. A virtual environment is recommended. The base package contains the PyTorch training framework. `solver` adds the JAX/Exponax teacher and `models` adds the P3D dependencies, LoRA and weight downloads. Optional extras: `plots`, `logging` and `dev`. The example uses full fine-tuning.

For NVIDIA training, install a PyTorch build appropriate to your system. The tested environment pairs PyTorch 2.4.1 with JAX 0.4.35. To run Exponax on a CUDA 12 device, install `jax[cuda12]==0.4.35` in the same environment. Set `solver_platform=cpu` to use the CPU teacher with a GPU student. The scripts disable JAX memory preallocation so it can share the GPU with PyTorch.

## Train with the packaged recipe

Compose a method recipe, a student profile and a task:

```bash
sat-download-weights p3d
sat-download-data --subsets kf3d
sat-train --method sat0_3d --model p3d_s --task kf3d
```

The `sat0_3d` recipe is the paper's SaT-0 ($\alpha = 0$, solver targets only), preceded by its SFT warm-up. It is a reusable starting point; [`examples/kolmogorov`](../examples/kolmogorov/) shows one complete setting.

The paper's notation maps to these configuration fields:

| Paper | Field |
| --- | --- |
| Rollout horizon $K$ | `rollout_horizon_init`, `rollout_horizon_max` |
| Lookahead depth $m_{\max}$ | `multistep_lookahead` |
| Branch-depth decay $\lambda$, trajectory decay $\gamma$ | `multistep_decay`, `trajectory_decay` |
| Per-step loss weights $\beta_1$, $\beta_2$ | `loss_config.mse.weight`, `loss_config.sobolev.weight` |
| Sobolev order $s$ | `loss_config.sobolev.order` |
| BPTT, DAgger/detach | `detach_rollout=false`, `detach_rollout=true` |
| State vectorization, solver vectorization | `solver_backend=state_vectorization`, `solver_backend=solver_vectorization` |

With $\alpha = 0$ the training loss is

$$
\mathcal{L} = \frac{1}{W_{\mathrm{dyn}}} \sum_{k=0}^{K-1} \sum_{j=1}^{m_k} \gamma^{k} \lambda^{j-1} \ell\left(\hat{u}_{k+j}, \mathcal{S}^{j}(\hat{u}_k)\right),
\qquad
m_k = \min(m_{\max}, K-k)
$$

Here $\mathcal{S}^{j}(\hat{u}_k)$ is the state the solver reaches after $j$ steps from the student state $\hat{u}_k$, with $\hat{u}_0 = u_0$, and $W_{\mathrm{dyn}}$ is the sum of the weights $\gamma^{k} \lambda^{j-1}$. No gradient flows through $\mathcal{S}$. The per-step loss between a prediction $\hat{u}$ and a solver target $u^{\mathcal{S}}$ is

$$
\ell(\hat{u}, u^{\mathcal{S}}) = \frac{\beta_1}{N} \sum_{\mathbf{x}} \left( \hat{u}(\mathbf{x}) - u^{\mathcal{S}}(\mathbf{x}) \right)^2 + \frac{\beta_2}{N} \sum_{\mathbf{k}} \left( 1 + \lvert \mathbf{k} \rvert^2 \right)^{s} \left\lvert \hat{f}(\mathbf{k}) - \hat{f}^{\mathcal{S}}(\mathbf{k}) \right\rvert^2
$$

The sums also run over the channels, and $N$ is the number of grid points times the number of channels. $\hat{f}$ and $\hat{f}^{\mathcal{S}}$ are orthonormal Fourier coefficients, so $s = 0$ makes the second term an MSE as well. $\mathbf{k}$ is the normalized frequency in cycles per grid cell, with each component between $-1/2$ and $1/2$.

Downloads require network access. Data, pretrained weights and results are not checked into Git. Relative data/output paths are resolved against your working directory: data goes to `Dataset/`, weights to `Weights/` and results to `Results/`. During training the student is validated on the validation split, which selects `best_model.pt`. The test split is only used for the final score.

```bash
# Override any configuration field; nested dictionaries support dot notation.
sat-train --method sat0_3d --model p3d_s --task kf3d \
  --set solver_platform=cpu batch_size=2 num_workers=0

# Print the resolved configuration without training (referenced data/weights must exist).
sat-train --method sat0_3d --model p3d_s --task kf3d --dry-run

# Generate fresh trajectories locally; the sidecar JSON records teacher physics.
sat-generate --list --cpu
sat-generate --task kf3d --cpu

# One Accelerate process per GPU.
accelerate launch --multi_gpu --num_processes 2 scripts/train.py \
  --method sat0_3d --model p3d_s --task kf3d
```

`detach_rollout=false` (BPTT) backpropagates through the student rollout; `true` (DAgger/detach) uses detached visited states and one-step re-forwards. Both retain multi-step solver targets, horizon curricula, optional replay, MSE/Sobolev losses and rejection of non-finite teacher targets. Keep the data's companion JSON with its NPY files so the teacher's physics match the dataset.

`sat-download-data` fetches the original datasets. `sat-generate` creates fresh data with the installed Exponax version and writes matching solver metadata; fresh trajectories need not be numerically identical to the original data. Generation refuses to overwrite existing files.

## Evaluate and resume

Use the configuration and checkpoint produced by training. `sat-evaluate` scores every trajectory in the given file and uses the validation split by default:

```bash
sat-evaluate --config /path/to/checkpoint-N/config.yaml \
  --checkpoint /path/to/checkpoint-N --device cpu --output metrics.json
sat-train --config /path/to/checkpoint-N/config.yaml --set resume=true
```

For a final test score use [`examples/kolmogorov/evaluate.py`](../examples/kolmogorov/evaluate.py), or pass the test file to `sat-evaluate` with `--data`. `sat-download-weights kf3d-sat0` fetches the released SaT-0 weights.

Resume uses the latest checkpoint for the saved run ID and its weights root. Full checkpoints contain model, optimizer, scheduler and training counters, including partial-epoch progress. To extend a finished run, increase `max_steps` and/or `num_epochs` through `--set`. Data-loader ordering and random generator states are not restored. Run with the same working-directory layout, or override dataset/results/weights roots when relocating an experiment. LoRA checkpoints also require the student's original base weights.

## Repository layout

```text
solver_teacher/
  trainer/          SaT-0/SFT loops, configuration and callbacks
  models/           Student protocol and P3D adapter
  solvers/          Exponax teacher and branch scheduling
  data/             NPY trajectory loaders
  losses/           MSE and Sobolev objectives
  curriculum/       Rollout horizon scheduling
  replay/           Optional replay buffer
  evaluation/       Autoregressive metrics
  visualization/    Training-curve and frame plots
  util/             Results/Weights run-directory layout
  cli/              Installed training/data/evaluation commands
  configs/          Packaged method, model, task and solver recipes
  _vendor/          Required third-party runtime source
scripts/            Thin wrappers for repository/Accelerate launches
examples/           The KF3D SaT-0 example
docs/               This usage guide
assets/             README figures
tests/              Release, training and loss tests (CPU, under a minute)
```

## Development

```bash
python -m pip install -e '.[solver,models,dev]'
pytest -q
python -m build
```

The GitHub Actions workflow tests CPU behavior and checks an installed wheel from outside the checkout. See [THIRD_PARTY.md](../THIRD_PARTY.md) for upstream notices.
