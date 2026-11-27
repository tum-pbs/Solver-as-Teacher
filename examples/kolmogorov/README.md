# 3D Kolmogorov flow with SaT-0

This example post-trains the pretrained P3D-S model on 3D Kolmogorov flow (KF3D, $64^3$, $\mathrm{Re} \approx 100$) with SaT-0, using [`kf3d_sat0.yaml`](kf3d_sat0.yaml). A single-step SFT warm-up is followed by SaT-0 training: the student rolls out its own predictions, and the Exponax solver supplies multi-step correction targets from the states it visits. This second stage uses no reference-trajectory loss ($\alpha = 0$ in the paper).

## Run

You need one CUDA GPU, the `solver` and `models` extras, and a CUDA build of JAX for the teacher (see the [installation notes](../../docs/usage.md#installation-notes)). Training takes about 16 h on one 48 GB NVIDIA A40.

Run the commands from the repository root. Data, weights and results are written to `Dataset/`, `Weights/` and `Results/` there; the config uses paths relative to it.

```bash
# About 10 GB of data
sat-download-weights p3d
sat-download-data --subsets kf3d
sat-train --config examples/kolmogorov/kf3d_sat0.yaml
python examples/kolmogorov/evaluate.py examples/kolmogorov/kf3d_sat0.yaml
```

`evaluate.py` prints the test RMSE after 10, 30 and 50 steps. Add `--output metrics.json` to also save the per-step error.

To evaluate the released weights of this run without training (0.8 GB of data, 46 MB of weights):

```bash
sat-download-weights kf3d-sat0
sat-download-data --subsets kf3d --splits test
python examples/kolmogorov/evaluate.py examples/kolmogorov/kf3d_sat0.yaml \
  --checkpoint Weights/released/p3d_s_kf3d_sat0.pt
```

To check your installation in about five minutes first, train for one epoch per stage under a separate run name. Pass the same overrides to `evaluate.py` so it finds that run:

```bash
SMOKE="num_epochs=1 warmup_phase.num_epochs=1 run_id=kf3d-smoke"
sat-train --config examples/kolmogorov/kf3d_sat0.yaml --set $SMOKE
python examples/kolmogorov/evaluate.py examples/kolmogorov/kf3d_sat0.yaml --set $SMOKE
```

Without a CUDA build of JAX, add `solver_platform=cpu` to run the teacher on the CPU; training is then much slower.

## How it works

| Stage | Setting |
| --- | --- |
| 1. SFT warm-up, single-step (plateau schedule) | 40 epochs, batch 32 |
| 2. SaT-0 (cosine schedule) | 160 epochs, batch 6 |
| Rollout horizon $K$ in stage 2 | $1 \to 5$ steps by epoch 120 |

Stage 2 minimizes

$$
\mathcal{L} = \frac{1}{W_{\mathrm{dyn}}} \sum_{k=0}^{K-1} \sum_{j=1}^{m_k} \gamma^{k} \lambda^{j-1} \ell\left(\hat{u}_{k+j}, \mathcal{S}^{j}(\hat{u}_k)\right),
\qquad
m_k = \min(m_{\max}, K-k)
$$

The solver branches up to $m_{\max} = 5$ steps ahead of each state $\hat{u}_k$ the student visits, but not beyond the end of the rollout. Each extra solver step ($\lambda = 0.9$) and each later starting state in the rollout ($\gamma = 0.9$) lowers the loss weight, and $W_{\mathrm{dyn}}$ is the sum of all weights. The per-step loss $\ell$ is the MSE plus $0.5$ times the $H^1$ Sobolev term (see the [usage guide](../../docs/usage.md#train-with-the-packaged-recipe)). The teacher's settings are pinned in `solver_config`, so they match the solver that generated the data.

The validation and test files each hold five different trajectories of 50 steps. After every epoch the model is rolled out for 50 steps on the validation trajectories, and the checkpoint with the lowest RMSE is kept as `best_model.pt` under `Weights/`. `evaluate.py` then rolls out that checkpoint in float32 for 50 steps from the first frame of the five test trajectories, and reports the RMSE over all steps and channels.

> **Note.** This example is one run (seed 24, cosine schedule, batch size 6, full fine-tuning) and gives a test RMSE of 0.1456 after 50 steps. The paper reports 0.1478 for SaT-0 with P3D-S on KF3D, the best run of its hyperparameter search. That run used the plateau schedule, gradient accumulation 2 and the checkpoint rule described in the paper's appendix, so the two numbers come from different experiments. GPU training is not bit-for-bit reproducible, so expect small differences.
