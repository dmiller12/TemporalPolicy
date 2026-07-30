from temporal_policy.env_runner.robomimic_runner import RobomimicRunner
import hydra
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)

def test():
    hydra.initialize(version_base=None, config_path="../temporal_policy/config", job_name="test")
    cfg = hydra.compose(config_name="task/lift_image")
    OmegaConf.set_struct(cfg, False)
    runner_cfg = cfg['task']['env_runner']
    runner_cfg['n_train'] = 1
    runner_cfg['n_test'] = 1
    runner_cfg['n_envs'] = 2
    runner_cfg['n_obs_steps'] = 1
    runner_cfg['n_action_steps'] = 1
    del runner_cfg['_target_']
    runner = RobomimicRunner(
        **runner_cfg, 
        output_dir='/tmp/test')

    # import pdb; pdb.set_trace()

    self = runner
    env = self.env
    obs, info = env.reset(seed=self.env_seeds)
    for i in range(10):
        _ = env.step(env.action_space.sample())

    imgs = env.render()

if __name__ == '__main__':
    test()
