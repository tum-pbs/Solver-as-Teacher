"""Training on CPU with a black-box teacher, rejection of non-finite targets, solver input hook."""

import inspect
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from accelerate.state import AcceleratorState
from torch.utils.data import TensorDataset

from solver_teacher.losses import build_loss
from solver_teacher.models.small_cnn import SmallCNN
from solver_teacher.solvers.base import PDESolver
from solver_teacher.trainer import SaTConfig, SaTTrainer


class Teacher:
    """Black-box stand-in for the solver: one step multiplies the state by 0.9."""

    macro_dt = 1.0
    supports_batch = True

    def step(self, state, **kwargs):
        return self.step_batch(state, **kwargs)

    def step_batch(self, states, dt=None, **kwargs):
        assert not states.requires_grad
        return states * 0.9

    def multi_step(self, state, n_steps, **kwargs):
        with torch.no_grad():
            return [state * 0.9 ** (i + 1) for i in range(n_steps)]


def _config(tmp_path, **changes):
    """A small CPU run: horizon 2, lookahead 2, MSE only, no callbacks or evaluation."""
    settings = dict(
        allow_from_scratch=True,
        model_name="small_cnn",
        model_type="SmallCNN",
        solver_platform="cpu",
        mixed_precision="no",
        num_workers=0,
        gradient_checkpointing=False,
        rollout_horizon_init=2,
        rollout_horizon_max=2,
        multistep_lookahead=2,
        solver_backend="state_vectorization",
        loss_config={"mse": {"weight": 1.0}},
        callbacks=[],
        eval_strategy="no",
        results_root=str(tmp_path / "results"),
        weights_root=str(tmp_path / "weights"),
    )
    settings.update(changes)
    return SaTConfig(**settings)


# Real training runs


@pytest.mark.parametrize("phase", ["sat", "sft"])
@pytest.mark.parametrize("detached", [False, True])
def test_real_cpu_training_uses_black_box_teacher(tmp_path, detached, phase):
    AcceleratorState._reset_state()
    torch.set_num_threads(1)
    c = _config(
        tmp_path,
        phase=phase,
        num_epochs=1,
        max_steps=1,
        batch_size=2,
        detach_rollout=detached,
        sft_detach_rollout=detached,
        lr_scheduler_type="constant",
    )
    model = SmallCNN()
    before = [p.detach().clone() for p in model.parameters()]
    x = torch.randn(4, 1, 8, 8)
    trainer = SaTTrainer(
        c,
        model,
        solver=Teacher(),
        loss_fn=build_loss(c),
        train_dataset=TensorDataset(x, torch.stack([x * 0.9, x * 0.81], dim=1)),
    )
    trainer.train()
    assert trainer.global_step == 1
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
    trainer.save_checkpoint()
    checkpoint = Path(trainer.run_manager.checkpoint_path(1))
    restored = SmallCNN.from_pretrained(checkpoint)
    for a, b in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(a, b)
    counter = (
        "_completed_sft_epochs" if phase == "sft" else "_completed_on_policy_epochs"
    )
    assert getattr(trainer, counter) == 0  # The first epoch is only half complete.
    trainer.accelerator.free_memory()
    AcceleratorState._reset_state()
    resumed_config = SaTConfig.from_yaml(
        str(checkpoint / "config.yaml"), set_overrides=["resume=true", "max_steps=2"]
    )
    resumed = SaTTrainer(
        resumed_config,
        SmallCNN(),
        solver=Teacher(),
        loss_fn=build_loss(resumed_config),
        train_dataset=TensorDataset(x, torch.stack([x * 0.9, x * 0.81], dim=1)),
    )
    assert resumed.global_step == 1
    resumed.train()
    assert resumed.global_step == 2
    assert getattr(resumed, counter) == 1
    assert any(
        not torch.equal(a, b)
        for a, b in zip(restored.parameters(), resumed.model.parameters())
    )
    resumed.accelerator.free_memory()
    AcceleratorState._reset_state()


@pytest.mark.parametrize(
    "phase,detached", [("sft", False), ("sat", False), ("sat", True)]
)
@pytest.mark.parametrize(
    "count,batch_size,drop_last", [(5, 4, False), (3, 4, False), (5, 4, True)]
)
def test_partial_batches_are_trained_on(
    tmp_path, phase, detached, count, batch_size, drop_last
):
    torch.set_num_threads(1)
    AcceleratorState._reset_state()

    class Dataset(TensorDataset):
        def __init__(self, *args):
            super().__init__(*args)
            self.visits = []

        def __getitem__(self, index):
            self.visits.append(index)
            return super().__getitem__(index)

    c = _config(
        tmp_path,
        phase=phase,
        num_epochs=2,
        max_steps=-1,
        batch_size=batch_size,
        sft_drop_last=drop_last,
        sat_drop_last=drop_last,
        detach_rollout=detached,
        sft_detach_rollout=detached,
        lr_scheduler_type="cosine",
        warmup_ratio=0,
    )
    x = torch.randn(count, 1, 4, 4)
    data = Dataset(x, torch.stack([x * 0.9, x * 0.81], dim=1))
    model = torch.nn.Conv2d(1, 1, 1)
    before = model.weight.detach().clone()
    trainer = SaTTrainer(
        c, model, solver=Teacher(), loss_fn=build_loss(c), train_dataset=data
    )
    trainer._solver_sanity_check = lambda: None
    batches = (
        count // batch_size if drop_last else (count + batch_size - 1) // batch_size
    )
    assert trainer._estimate_total_steps() == 2 * batches
    trainer.train()
    assert trainer.global_step == 2 * batches
    assert len(data.visits) == 2 * (batches * batch_size if drop_last else count)
    if not drop_last:
        assert sorted(data.visits) == sorted(list(range(count)) * 2)
    assert not torch.equal(before, model.weight)
    assert trainer.lr_scheduler.last_epoch == trainer.global_step
    trainer.accelerator.free_memory()
    AcceleratorState._reset_state()


def test_warmup_preserves_paths_and_shortens_horizon(tmp_path):
    c = SaTConfig(
        allow_from_scratch=True,
        rollout_horizon_init=4,
        rollout_horizon_max=8,
        train_data_path=str(tmp_path / "train.npy"),
        solver_config={"dt": 0.25},
        warmup_phase={"num_epochs": 1, "rollout_horizon_max": 1},
    )
    warmup = c.build_warmup_config()
    assert warmup.phase == "sft"
    assert warmup.rollout_horizon_init == warmup.rollout_horizon_max == 1
    assert warmup.solver_config["dt"] == 0.25
    assert warmup.train_data_path == c.train_data_path


# Non-finite teacher targets are dropped before the loss


def _targets(K, depths, bad=()):
    """``{k: [S^1(u_k), ..., S^depths(u_k)]}``; the ``(k, j)`` in ``bad`` are NaN."""
    return {
        k: [
            torch.ones(2, 1, 4, 4) * (float("nan") if (k, j) in bad else 1.0)
            for j in range(depths)
        ]
        for k in range(K)
    }


def test_nonfinite_teacher_targets_are_dropped():
    trainer = SaTTrainer.__new__(SaTTrainer)
    trainer.config = SimpleNamespace(multistep_decay=1.0, trajectory_decay=1.0)
    states = [torch.zeros(2, 1, 4, 4) for _ in range(4)]

    # S^{j+1} is computed from S^j, so a bad target drops the deeper ones too.
    targets = _targets(3, 3, bad={(1, 1)})
    out, kept, dropped = trainer._reject_nonfinite_teacher_targets(targets, states, 3)
    assert [len(out[k]) for k in range(3)] == [3, 1, 3]
    assert (kept, dropped) == (7, 2)
    assert all(torch.isfinite(x).all() for k in range(3) for x in out[k])

    # A bad first step drops the whole branch; one infinite element is enough.
    x = torch.ones(2, 1, 4, 4)
    x[1, 0, 1, 1] = float("inf")
    targets = {0: [torch.ones(2, 1, 4, 4)], 1: [x]}
    out, kept, dropped = trainer._reject_nonfinite_teacher_targets(targets, states, 2)
    assert out[1] == [] and (kept, dropped) == (1, 1)
    assert trainer._teacher_rejections == 3


def test_every_training_path_guards_against_nonfinite_values():
    # A non-finite SFT loss or gradient must not reach the optimizer.
    source = inspect.getsource(SaTTrainer.train_sft)
    guard = source.index("if not torch.isfinite(loss):")
    assert guard < source.index("self.optimizer.step()")
    assert "grad_ok" in source
    # Both on-policy updates (BPTT and detached) filter the teacher targets.
    for fn in (SaTTrainer.train_on_policy, SaTTrainer._step_dagger_incremental):
        assert "_reject_nonfinite_teacher_targets" in inspect.getsource(fn), fn.__name__


# Solver hook that adjusts student states before solving


class _ProjectingSolver(PDESolver):
    def __init__(self, enabled):
        self.enabled = enabled
        self.projection_inputs = []

    @property
    def projects_model_inputs(self):
        return self.enabled

    @property
    def supports_batch(self):
        return True

    @property
    def macro_dt(self):
        return 0.1

    def project_model_input_batch(self, u):
        self.projection_inputs.append(u.clone())
        return u + 10.0

    def step(self, u, dt=None):
        return self.step_batch(u.unsqueeze(0), dt)[0]

    def step_batch(self, u, dt=None):
        return u + 1.0


def _branching(solver, backend):
    """Just the trainer's target branching, bound to a stub."""
    stub = SimpleNamespace(
        config=SimpleNamespace(
            solver_backend=backend, multistep_lookahead=2, multistep_strategy="truncate"
        ),
        solver=solver,
        solver_pool=None,
    )
    stub._get_solver_dt = lambda: solver.macro_dt
    for name in (
        "_prepare_solver_branch_input",
        "_compute_multistep_targets",
        "_compute_multistep_targets_solver_vectorized",
        "_compute_multistep_targets_state_vectorized",
    ):
        setattr(stub, name, getattr(SaTTrainer, name).__get__(stub))
    return stub


@pytest.mark.parametrize("backend", ["state_vectorization", "solver_vectorization"])
def test_solver_input_hook_sees_only_student_states(backend):
    states = [torch.full((2, 1, 2, 2), float(k)) for k in range(3)]

    solver = _ProjectingSolver(enabled=True)
    targets = _branching(solver, backend)._compute_multistep_targets(states, K=3)
    # k=0 is the dataset state. Only the student's states k=1 and k=2 are projected.
    assert len(solver.projection_inputs) == 2
    assert torch.equal(solver.projection_inputs[0], states[1])
    assert torch.equal(solver.projection_inputs[1], states[2])
    means = {k: [float(t.mean()) for t in targets[k]] for k in range(3)}
    assert means == {0: [1.0, 2.0], 1: [12.0, 13.0], 2: [13.0]}

    solver = _ProjectingSolver(enabled=False)
    targets = _branching(solver, backend)._compute_multistep_targets(states, K=3)
    assert solver.projection_inputs == []
    assert [float(targets[k][0].mean()) for k in range(3)] == [1.0, 2.0, 3.0]
