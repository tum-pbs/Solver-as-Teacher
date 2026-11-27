<h1 align="center">
  <img src="assets/images/logo.svg" width="100" alt="SaT logo"/>
  <br>Solver-as-Teacher (SaT)<br>
</h1>
<h4 align="center">Solver-Guided On-Policy Post-Training Framework for PDE Foundation Models</h4>
<p align="center">
<img src="https://img.shields.io/badge/NeurIPS-2026-8A2BE2" alt="NeurIPS 2026"/>
<a href="https://tum-pbs.github.io/Solver-as-Teacher/">
  <img src="https://img.shields.io/badge/Project-Page-1A56DB" alt="Project page"/>
</a>
<!-- TODO(before release): add the arXiv badge once the identifier is known.
<a href="https://arxiv.org/abs/XXXX.XXXXX">
  <img src="https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b?logo=arxiv" alt="Read on arXiv"/>
</a>
-->
<a href="https://huggingface.co/datasets/thuerey-group/Solver-as-Teacher">
  <img src="https://img.shields.io/badge/Huggingface-Data%20%26%20Weights-FFD21E?logo=huggingface" alt="Data and weights on Hugging Face"/>
</a>
</p>
<p align="center"><b>Project page:</b> <a href="https://tum-pbs.github.io/Solver-as-Teacher/">tum-pbs.github.io/Solver-as-Teacher</a></p>
<img src="assets/images/fields_3d.png" alt="3D fields after 50 autoregressive rollout steps: pretrained, SFT, OPD, SaT-0 and reference"/>
<p align="center"><em>Volumetric fields after 50 autoregressive rollout steps. SaT-0 stays close to the solver reference (Ref.).</em></p>

## About
* **What is SaT?**

SaT is an on-policy post-training framework for PDE foundation models (PDE-FMs). The pretrained model (the student) rolls out its own predictions, a numerical solver (the teacher) computes where the physics would go from each state the student visits, and the student is trained on these corrections.

* **How is SaT different from other post-training methods?**

(1) SaT is ***on-policy***: supervised fine-tuning (SFT) trains on pre-generated states, while SaT trains on the states the model produces in its own autoregressive rollout.

(2) SaT uses a ***numerical solver as the teacher***: its targets follow the governing PDE up to discretization error, whereas on-policy distillation (OPD) from a larger model inherits that model's errors.

(3) SaT treats the solver as a ***black box*** and batches its multi-step branches: no gradient flows through the solver, and in the paper's benchmark state vectorization is about $13\times$ faster than sequential execution.

<img src="assets/images/overview.png" alt="SaT overview: student rollout, solver branching, training objective and solver vectorization"/>


## Paper Info

<h4 align="center">Solver-as-Teacher: Solver-Guided On-Policy Post-Training Framework for PDE Foundation Models</h4>
<h6 align="center">Hao Wei<sup>1</sup>, Shangzhe Li<sup>2</sup>, and <a href="https://ge.in.tum.de/about/n-thuerey/">Nils Thuerey</a><sup>1,3</sup></h6>
<h6 align="center"><sup>1</sup>Technical University of Munich &nbsp; <sup>2</sup>UNC Chapel Hill &nbsp; <sup>3</sup>Munich Center for Machine Learning</h6>

***Abstract:*** PDE foundation models (PDE-FMs) promise general-purpose surrogate simulation, yet deploying a pretrained model to a new physical regime inevitably introduces distribution mismatch, demanding task-specific post-training. The dominant approach, supervised fine-tuning (SFT), is fundamentally off-policy: the model trains on pre-generated states but is evaluated autoregressively on its own. In chaotic regimes, this mismatch is catastrophic as per-step errors compound exponentially along the Lyapunov spectrum, and exact pointwise trajectory matching beyond the predictability horizon becomes an ill-posed training signal. To resolve this, we introduce **Solver-as-Teacher (SaT)**, an on-policy post-training framework for PDE-FMs. During training, the student rolls out autoregressively; a numerical solver branches multi-step correction targets from each student-visited state; and the student is updated against these solver corrections, learning to correct its own rollout dynamics. We instantiate SaT in a unified post-training suite with SFT, physics-informed temporal alignment, and learned-teacher on-policy distillation. Across seven 2D/3D PDE benchmarks and six pretrained PDE-FMs, SaT variants achieve the lowest 50-step rollout RMSE in 23 of 24 in-distribution model–task pairs. The best SaT variant reduces RMSE over SFT up to 90.0%, and SaT gives the lowest RMSE on all seven OOD parameter-shift benchmarks.

***Cite as:***

```latex
@inproceedings{wei2026sat,
  title     = {Solver-as-Teacher: Solver-Guided On-Policy Post-Training
               Framework for {PDE} Foundation Models},
  author    = {Hao Wei and Shangzhe Li and Nils Thuerey},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## User Guide
### Installation
Python 3.10+ is required.
```bash
git clone https://github.com/tum-pbs/Solver-as-Teacher
cd Solver-as-Teacher
pip install -e '.[solver,models]'
```
To train on an NVIDIA GPU, see the [installation notes](docs/usage.md#installation-notes).

### Example: KF3D with SaT-0
The [KF3D example](examples/kolmogorov/) post-trains P3D-S on 3D Kolmogorov flow and evaluates it. It gives a test RMSE of 0.1456 after 50 steps.

Evaluate the released weights (0.8 GB of data):
```bash
sat-download-weights kf3d-sat0
sat-download-data --subsets kf3d --splits test
python examples/kolmogorov/evaluate.py examples/kolmogorov/kf3d_sat0.yaml \
  --checkpoint Weights/released/p3d_s_kf3d_sat0.pt
```

Or train them yourself (about 10 GB of data, one GPU):
```bash
sat-download-weights p3d
sat-download-data --subsets kf3d
sat-train --config examples/kolmogorov/kf3d_sat0.yaml
python examples/kolmogorov/evaluate.py examples/kolmogorov/kf3d_sat0.yaml
```

> **Note.** This example is a separate run from the paper's, which reports 0.1478 for this model and task (see the [example notes](examples/kolmogorov/README.md)).

The [usage guide](docs/usage.md) covers the packaged recipe, configuration fields and their paper notation, data generation, evaluation, resuming and development.

## Additional Info
This project is part of the physics-based deep learning topic in the [**Physics-based Simulation group**](https://ge.in.tum.de/) at TUM.

SaT-owned code is released under the [MIT license](LICENSE). Bundled third-party code retains its own terms, see [THIRD_PARTY.md](THIRD_PARTY.md).
