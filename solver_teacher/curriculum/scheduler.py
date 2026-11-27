"""Curriculum scheduler for rollout horizon annealing.

Controls how the rollout horizon K grows over training epochs,
starting small and increasing to allow the model to stabilize
before tackling long horizons.
"""

from __future__ import annotations


class CurriculumScheduler:
    """Rollout horizon scheduler.

    Parameters
    ----------
    K_init : int
        Initial horizon.
    K_max : int
        Maximum horizon (cap).
    end_epoch : int
        Epoch at which K reaches K_max. The horizon grows linearly or
        exponentially from K_init to K_max over [0, end_epoch], then
        stays at K_max for all subsequent epochs.
    schedule : str
        ``"linear"`` — ``K = K_init + (K_max - K_init) * epoch / end_epoch``.
        ``"exponential"`` — ``K = K_init * (K_max / K_init) ^ (epoch / end_epoch)``.
    """

    def __init__(
        self,
        K_init: int = 5,
        K_max: int = 50,
        end_epoch: int = 50,
        schedule: str = "linear",
    ):
        self.K_init = K_init
        self.K_max = K_max
        self.end_epoch = max(end_epoch, 1)  # avoid div-by-zero
        self.schedule = schedule

    def get_horizon(self, iteration: int) -> int:
        if iteration >= self.end_epoch:
            return self.K_max

        t = iteration / self.end_epoch  # progress in [0, 1)

        if self.schedule == "exponential":
            # K_init * (K_max / K_init)^t — smooth log-space interpolation
            ratio = self.K_max / max(self.K_init, 1)
            K = int(self.K_init * (ratio**t))
        else:
            # Linear interpolation
            K = int(self.K_init + (self.K_max - self.K_init) * t)

        return min(max(K, self.K_init), self.K_max)

    def get_stage_epochs(self) -> list[int]:
        """Calculate the number of epochs spent at each K value during curriculum.

        Returns
        -------
        list[int]
            List of epoch counts for each K stage. For example, if K goes
            1→2→3 over 60 epochs with transitions at epochs 30 and 45,
            returns [30, 15, 15].

        Note
        ----
        Only counts epochs up to end_epoch (the curriculum period).
        Does not include post-curriculum epochs where K stays at K_max.
        """
        if self.K_init == self.K_max:
            # No curriculum, single stage
            return [self.end_epoch]

        stage_epochs = []
        current_K = self.K_init
        stage_start = 0

        for epoch in range(self.end_epoch):
            K = self.get_horizon(epoch)
            if K != current_K:
                # Stage transition detected
                stage_epochs.append(epoch - stage_start)
                stage_start = epoch
                current_K = K

        # Add final stage (from last transition to end_epoch)
        final_stage_length = self.end_epoch - stage_start
        if final_stage_length > 0:
            stage_epochs.append(final_stage_length)

        return stage_epochs

    def get_min_stage_epochs(self) -> int:
        """Get the minimum number of epochs in any curriculum stage.

        Returns
        -------
        int
            Minimum epoch count across all K stages. Useful for setting
            plateau patience as a fraction of the shortest stage.
        """
        stage_epochs = self.get_stage_epochs()
        return min(stage_epochs) if stage_epochs else self.end_epoch

    @classmethod
    def from_config(cls, config) -> "CurriculumScheduler":
        return cls(
            K_init=config.rollout_horizon_init,
            K_max=config.rollout_horizon_max,
            end_epoch=config.rollout_horizon_end_epoch,
            schedule=config.rollout_horizon_schedule,
        )
