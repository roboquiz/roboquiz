"""Evaluate the dataset instruction against measured simulation state."""
from Metrics.prompt_adapter import PromptTaskMixin
from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager


class set_button_colors(PromptTaskMixin, TaskEnv):
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 700

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
