from typing import List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from robomimic.envs.env_robosuite import EnvRobosuite
import robomimic.utils.obs_utils as ObsUtils

class RobomimicImageWrapper(gym.Env):
    def __init__(
        self,
        env: EnvRobosuite,
        shape_meta: dict,
        init_state: Optional[np.ndarray] = None,
        use_cached_rendering=True,
        render_obs_key="agentview_image",
        render_hw=(256, 256),
        render_camera_name="agentview",
    ):

        self.env = env
        self.render_obs_key = render_obs_key
        self.init_state = init_state
        self.seed_state_map = dict()
        self._seed = None
        self.shape_meta = shape_meta
        self.use_cached_rendering = use_cached_rendering
        self.render_cache = None
        self.has_reset_before = False
        self.render_camera_name = render_camera_name
        self.render_hw = render_hw

        # setup spaces
        action_shape = shape_meta["action"]["shape"]
        action_space = spaces.Box(low=-1, high=1, shape=action_shape, dtype=np.float32)
        self.action_space = action_space

        observation_space = spaces.Dict()
        for key, value in shape_meta["obs"].items():
            shape = value["shape"]
            min_value, max_value = -1, 1
            if key.endswith("image"):
                min_value, max_value = 0, 1
            elif key.endswith("quat"):
                min_value, max_value = -1, 1
            elif key.endswith("qpos"):
                min_value, max_value = -1, 1
            elif key.endswith("pos"):
                # better range?
                min_value, max_value = -1, 1
            else:
                min_value, max_value = -1, 1
                print("Using default max/min value for key", key)
                # raise RuntimeError(f"Unsupported type {key}")

            this_space = spaces.Box(
                low=min_value, high=max_value, shape=shape, dtype=np.float32
            )
            observation_space[key] = this_space
        self.observation_space = observation_space

    def get_observation(self, raw_obs=None):
        if raw_obs is None:
            raw_obs = self.env.get_observation()

        if self.use_cached_rendering:
            self.render_cache = raw_obs[self.render_obs_key]

        obs = dict()
        for key in self.observation_space.keys():
            if ObsUtils.key_is_obs_modality(key=key, obs_modality="rgb"):
                obs[key] = ObsUtils.process_obs(obs=raw_obs[key], obs_key=key)
            else:
                obs[key] =  raw_obs[key]
            
        return obs

    def seed(self, seed=None):
        np.random.seed(seed=seed)
        self._seed = seed

    def reset(self, seed=None, options=None):
        self.seed(seed)
        if self.init_state is not None:
            if not self.has_reset_before:
                # the env must be fully reset at least once to ensure correct rendering
                self.env.reset()
                self.has_reset_before = True

            # always reset to the same state
            # to be compatible with gym
            raw_obs = self.env.reset_to({"states": self.init_state})
        elif self._seed is not None:
            # reset to a specific seed
            seed = self._seed
            if seed in self.seed_state_map:
                # env.reset is expensive, use cache
                raw_obs = self.env.reset_to({"states": self.seed_state_map[seed]})
            else:
                # robosuite's initializes all use numpy global random state
                np.random.seed(seed=seed)
                raw_obs = self.env.reset()
                state = self.env.get_state()["states"]
                self.seed_state_map[seed] = state
            self._seed = None
        else:
            # random reset
            raw_obs = self.env.reset()

        # return obs
        obs = self.get_observation(raw_obs)
        return obs, {}

    def step(self, action):
        raw_obs, reward, done, info = self.env.step(action)
        obs = self.get_observation(raw_obs)
        return obs, reward, done, False, info

    def render(self, mode="rgb_array"):
        if self.use_cached_rendering:
            if self.render_cache is None:
                raise RuntimeError("Must run reset or step before render.")
            img = self.render_cache
            return img
        else:
            h, w = self.render_hw
            return self.env.render(
                mode=mode, height=h, width=w, camera_name=self.render_camera_name
            )

    def get_projection_matrix(self, camera_name: str = "agentview"):
        base_env = self.env.env
        if not hasattr(base_env, "sim"):
            return None

        sim = base_env.sim

        try:
            camera_id = sim.model.camera_name2id(camera_name)
        except ValueError:
            print(f"Warning: Camera '{camera_name}' not found.")
            return None

        camera_pose = np.eye(4)
        camera_pose[:3, :3] = sim.data.cam_xmat[camera_id].reshape(3, 3).T
        camera_pose[:3, 3] = -camera_pose[:3, :3] @ sim.data.cam_xpos[camera_id]

        fovy = sim.model.cam_fovy[camera_id]
        height, width = self.render_hw

        f = 0.5 * height / np.tan(np.deg2rad(fovy) / 2)
        cx = width / 2
        cy = height / 2

        intrinsic = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])

        # changes to +z in forward direction
        graphics_correction = np.array(
            [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]]
        )
        extrinsic = graphics_correction @ camera_pose

        projection_matrix = intrinsic @ extrinsic[:3, :]

        return projection_matrix

    def close(self):
        self.env.env.close()

