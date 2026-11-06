"""ig_voice: a table for InteractionGym's voice-commanded robot (IG_Bridge). The layouts come from InteractionGym's task
generator (Eval_Layout/.../ig_voice_<i>.json); success is judged by InteractionGym, so this task never ends an episode
itself: its reward is never reached and its step limit is out of reach."""

from env.environment.task_env import TaskEnv
from env.reward_manager.reward_manager import RewardManager


class ig_voice(TaskEnv):
    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 10**7

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def _anchor(self):
        labels = self.reward_manager.func_parser.get_label_by_prefix("obj")[0]
        return labels[0] if labels else None

    def run_reward(self):
        anchor = self._anchor()
        if anchor is not None:  # (an object 50 m up: never)
            self.reward_manager.check([self.reward_manager.is_lift(label=anchor, z_threshold=50.0)])

    def gen_instruction(self, env_idx):
        return ["Do what the person asks."]
