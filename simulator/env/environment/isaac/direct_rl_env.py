from isaaclab.envs.direct_rl_env import DirectRLEnv
from Metrics.timing import optional_span


class CustomDirectRLEnv(DirectRLEnv):
    def sim_step(self, render: bool = True):
        timing = getattr(self, "timing_recorder", None)
        is_rendering = self.sim.has_gui() or self.sim.has_rtx_sensors()

        with optional_span(timing, "sim_step_total_wall"):
            for _ in range(self.cfg.decimation):
                self._sim_step_counter += 1
                with optional_span(timing, "scene_write_to_sim_wall"):
                    self.scene.write_data_to_sim()
                with optional_span(timing, "physics_backend_step_wall"):
                    self.sim.step(render=False)
                if (
                    self.cfg.sim.render_interval > 0
                    and self._sim_step_counter % self.cfg.sim.render_interval == 0
                    and is_rendering
                    and render
                ):
                    with optional_span(timing, "render_update_wall"):
                        self.sim.render()
                with optional_span(timing, "scene_state_update_wall"):
                    self.scene.update(dt=self.physics_dt)
                physical_observer = getattr(self, 'physical_observation_hook', None)
                if physical_observer is not None:
                    physical_observer()

        self.episode_length_buf += 1
        self.common_step_counter += 1

        if self.cfg.events:
            if "interval" in self.event_manager.available_modes:
                self.event_manager.apply(mode="interval", dt=self.step_dt)

        return self.extras
