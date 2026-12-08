"""Measured prompt task with physical score and final reward."""
from Metrics.six_task_runtime import SixTaskMixin
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager


class clear_keyboard_then_close_laptop(SixTaskMixin, TaskEnv):
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 900

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
