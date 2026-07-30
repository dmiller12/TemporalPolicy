import collections
import copy
import math
import os
import pathlib
from contextlib import nullcontext

import dill
import gymnasium as gym
import h5py
import numpy as np
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.file_utils as FileUtils
import robomimic.utils.obs_utils as ObsUtils
import torch
import torch.nn as nn
import tqdm
import wandb
import wandb.sdk.data_types.video as wv
from torchvision.transforms.v2 import CenterCrop

from temporal_policy.common.pytorch_util import dict_apply
from temporal_policy.common.robomimic_util import set_control_delta
from temporal_policy.dataset.robomimic_replay_dataset import _obs_to_action
from temporal_policy.env.robomimic.robomimic_image_wrapper import RobomimicImageWrapper
from temporal_policy.env_runner.base_runner import BaseRunner
from temporal_policy.gym_util.async_vector_env import CustomAsyncVectorEnv
from temporal_policy.gym_util.multistep_wrapper import MultiStepWrapper
from temporal_policy.gym_util.sync_vector_env import SyncVectorEnv
from temporal_policy.gym_util.video_recording_wrapper import (
    VideoRecorder,
    VideoRecordingWrapper,
)
from temporal_policy.model.common.rotation_transformer import RotationTransformer
from temporal_policy.policy.base_policy import BasePolicy


def compute_trajectory_metrics(actions, dt=0.1):

    chunk, T, F = actions.shape
    actions_flat = actions.reshape(chunk * T, F)

    if F <= 7:
        # single arm
        translations = actions_flat[:, :3]
    else:
        # dual arm
        translations = actions_flat[:, [0, 1, 2, 7, 8, 9]]

    kernel = np.array([-0.5, 1.0, 0.0, -1.0, 0.5]) / (dt**3)

    jerks = []
    for axis in range(translations.shape[1]):
        # Convolve 1D arrays
        j = np.convolve(translations[:, axis], kernel, mode="valid")
        jerks.append(j)
    jerk_seq = np.stack(jerks, axis=-1)
    jerk_magnitude = np.sum(jerk_seq**2, axis=-1)
    rms_jerk = np.sqrt(np.mean(jerk_magnitude))

    velocity = np.linalg.norm(translations[1:] - translations[:-1], axis=-1)

    boundary_indices = np.arange(chunk - 1, velocity.shape[0], chunk)

    # Create mask for internal steps (everything NOT a boundary)
    all_indices = np.arange(velocity.shape[0])
    is_boundary = np.isin(all_indices, boundary_indices)

    # 4. Extract Metrics
    boundary_jumps = velocity[is_boundary]
    internal_steps = velocity[~is_boundary]

    avg_internal = internal_steps.mean()
    avg_boundary = boundary_jumps.mean()

    consistency_ratio = avg_boundary / (avg_internal + 1e-6)

    return float(rms_jerk), float(consistency_ratio)


def compute_transport(collector, unormalize_fn, undo_transform_fn, radius=0.1):

    traj_steps = torch.tensor(np.array(collector.traj))

    dist_standardized = torch.norm(traj_steps[1:] - traj_steps[:-1], p=2, dim=-1)
    total_dist_standardized = dist_standardized.sum(dim=0).sum(dim=-1)
    direct_dist_standardized = torch.norm(traj_steps[-1] - traj_steps[0], p=2, dim=-1).sum(
        dim=-1
    )
    straightness_standardized = total_dist_standardized / direct_dist_standardized

    n_step, B, T, F = traj_steps.shape
    traj_flat = traj_steps.view(n_step * B, T, F)

    action_pred = unormalize_fn(traj_flat)
    action_pred = undo_transform_fn(action_pred.detach().to("cpu"))
    action_pred = torch.tensor(action_pred)

    action_pred = action_pred.view(n_step, B, T, -1)
    num_features = action_pred.shape[-1]

    arm_slices = []
    if num_features >= 14:  # Dual Arm
        half = num_features // 2
        arm_slices.append({"trans": slice(0, 3), "rot": slice(3, 6)})  # Arm 1
        arm_slices.append(
            {"trans": slice(half, half + 3), "rot": slice(half + 3, half + 6)}
        )  # Arm 2
    else:  # Single Arm
        arm_slices.append({"trans": slice(0, 3), "rot": slice(3, 6)})

    system_total_transport = 0.0
    system_direct_distance = 0.0

    rot_transform = RotationTransformer("axis_angle", "quaternion")
    for arm in arm_slices:

        translation = action_pred[..., arm["trans"]]
        axis_angle = action_pred[..., arm["rot"]]

        trans_diffs = translation[1:] - translation[:-1]
        step_dist = torch.norm(trans_diffs, p=2, dim=-1)
        norms = torch.norm(trans_diffs, p=2, dim=-1, keepdim=True) + 1e-8
        unit_headings = trans_diffs / norms # (n_step-1, B, T, 3)

        curvature_steps = torch.norm(unit_headings[1:] - unit_headings[:-1], p=2, dim=-1)
        raw_curvature = curvature_steps.mean(dim=-1)
        total_trans_dist = step_dist.sum(dim=0).sum(dim=-1)

        quat = rot_transform.forward(axis_angle)
        dot_products = (quat[:-1] * quat[1:]).sum(dim=-1).abs()
        dot_products = torch.clamp(dot_products, -1.0 + 1e-7, 1.0 - 1e-7)

        step_theta = 2.0 * torch.acos(dot_products)
        total_rot_dist = step_theta.sum(dim=0).sum(dim=-1)

        system_total_transport += total_trans_dist + radius * total_rot_dist

        # direct translation
        direct_diff_trans = translation[-1] - translation[0]
        direct_dist_trans = torch.norm(direct_diff_trans, p=2, dim=-1).sum(
            dim=-1
        )  # (B,)

        # direct rotation
        q_start, q_end = quat[0], quat[-1]
        dot_direct = (q_start * q_end).sum(dim=-1).abs()
        dot_direct = torch.clamp(dot_direct, -1.0 + 1e-7, 1.0 - 1e-7)
        direct_dist_rot = (2.0 * torch.acos(dot_direct)).sum(dim=-1)  # (B,)

        system_direct_distance += direct_dist_trans + (radius * direct_dist_rot)

    straightness = system_total_transport / (system_direct_distance + 1e-6)

    return system_total_transport, straightness, total_dist_standardized, straightness_standardized


class Collector:
    def __init__(self):
        self.reset()

    def reset(self):
        self.vel = []
        self.traj = []
        self.t = []

    def add(self, vel, traj, t):
        self.vel.append(vel.detach().to("cpu").float().numpy())
        self.traj.append(traj.detach().to("cpu").float().numpy())
        self.t.append(t.detach().to("cpu").float().numpy())


def create_env(env_meta, shape_meta, render_offscreen=True, use_image_obs=True):
    modality_mapping = collections.defaultdict(list)
    for key, attr in shape_meta["obs"].items():
        modality_mapping[attr.get("type", "low_dim")].append(key)
    ObsUtils.initialize_obs_modality_mapping_from_dict(modality_mapping)

    env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=render_offscreen,
        use_image_obs=use_image_obs,
    )
    return env


class RobomimicRunner(BaseRunner):
    """
    Robomimic envs already enforces number of steps.
    """

    def __init__(
        self,
        output_dir,
        dataset_path,
        coupling,
        shape_meta: dict,
        n_train=10,
        n_train_vis=3,
        train_start_idx=0,
        n_test=22,
        n_test_vis=6,
        crop_shape=None,
        action_0_as_obs=False,
        test_start_seed=10000,
        max_steps=400,
        n_obs_steps=2,
        n_action_steps=8,
        horizon=16,
        render_obs_key="agentview_image",
        fps=10,
        crf=22,
        abs_action=False,
        use_cached_rendering=None,
        tqdm_interval_sec=5.0,
        use_amp=True,
        n_envs=None,
    ):
        super().__init__(output_dir)

        if n_envs is None:
            n_envs = n_train + n_test

        # assert n_obs_steps <= n_action_steps
        dataset_path = os.path.expanduser(dataset_path)
        robosuite_fps = 20
        steps_per_render = max(robosuite_fps // fps, 1)

        # read from dataset
        env_meta = FileUtils.get_env_metadata_from_dataset(dataset_path)

        use_image_obs = False
        for key in shape_meta["obs"].keys():
            if "image" in key:
                use_image_obs = True

        if use_cached_rendering is None:
            use_cached_rendering = False
            for key in shape_meta["obs"].keys():
                if "image" in key:
                    use_cached_rendering = True

        rotation_transformer = None
        if abs_action:
            set_control_delta(env_meta["env_kwargs"]["controller_configs"], False)
            rotation_transformer = RotationTransformer("axis_angle", "rotation_6d")

        if coupling is None:
            env_n_obs_steps = (
                n_action_steps  # match action steps so we have full history
            )

        else:
            env_n_obs_steps = horizon

        shape_meta_dummy = copy.deepcopy(shape_meta)
        for key, attr in shape_meta_dummy["obs"].items():
            dtype = attr.get("type", "low_dim")
            if dtype == "action_0":
                shape_meta_dummy["obs"][key]["type"] = "low_dim"

        def env_fn():
            robomimic_env = create_env(
                env_meta=env_meta,
                shape_meta=shape_meta_dummy,
                render_offscreen=True,
                use_image_obs=use_image_obs,
            )
            # Robosuite's hard reset causes excessive memory consumption.
            # Disabled to run more envs.
            # https://github.com/ARISE-Initiative/robosuite/blob/92abf5595eddb3a845cd1093703e5a3ccd01e77e/robosuite/environments/base.py#L247-L248
            robomimic_env.env.hard_reset = False
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    RobomimicImageWrapper(
                        env=robomimic_env,
                        shape_meta=shape_meta,
                        init_state=None,
                        render_obs_key=render_obs_key,
                        use_cached_rendering=use_cached_rendering,
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec="h264",
                        input_pix_fmt="rgb24",
                        crf=crf,
                        thread_type="FRAME",
                        thread_count=1,
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render,
                ),
                n_obs_steps=env_n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        # For each process the OpenGL context can only be initialized once
        # Since AsyncVectorEnv uses fork to create worker process,
        # a separate env_fn that does not create OpenGL context (enable_render=False)
        # is needed to initialize spaces.
        def dummy_env_fn():
            robomimic_env = create_env(
                env_meta=env_meta,
                shape_meta=shape_meta_dummy,
                render_offscreen=False,
                use_image_obs=use_image_obs,
            )
            return MultiStepWrapper(
                VideoRecordingWrapper(
                    RobomimicImageWrapper(
                        env=robomimic_env,
                        shape_meta=shape_meta,
                        init_state=None,
                        render_obs_key=render_obs_key,
                        use_cached_rendering=use_cached_rendering,
                    ),
                    video_recoder=VideoRecorder.create_h264(
                        fps=fps,
                        codec="h264",
                        input_pix_fmt="rgb24",
                        crf=crf,
                        thread_type="FRAME",
                        thread_count=1,
                    ),
                    file_path=None,
                    steps_per_render=steps_per_render,
                ),
                n_obs_steps=env_n_obs_steps,
                n_action_steps=n_action_steps,
                max_episode_steps=max_steps,
            )

        env_fns = [env_fn] * n_envs
        env_seeds = list()
        env_prefixs = list()
        env_init_fn_dills = list()

        # train
        with h5py.File(dataset_path, "r") as f:
            for i in range(n_train):
                train_idx = train_start_idx + i
                enable_render = i < n_train_vis
                init_state = f[f"data/demo_{train_idx}/states"][0]

                def init_fn(env, init_state=init_state, enable_render=enable_render):
                    # setup rendering
                    # video_wrapper
                    assert isinstance(env.env, VideoRecordingWrapper)
                    env.env.video_recoder.stop()
                    env.env.file_path = None
                    if enable_render:
                        filename = pathlib.Path(output_dir).joinpath(
                            "media", wv.util.generate_id() + ".mp4"
                        )
                        filename.parent.mkdir(parents=False, exist_ok=True)
                        filename = str(filename)
                        env.env.file_path = filename

                    # switch to init_state reset
                    assert isinstance(env.env.env, RobomimicImageWrapper)
                    env.env.env.init_state = init_state

                env_seeds.append(train_idx)
                env_prefixs.append("train/")
                env_init_fn_dills.append(dill.dumps(init_fn))

        # test
        for i in range(n_test):
            seed = test_start_seed + i
            enable_render = i < n_test_vis

            # NOTE: Better to do this from reset options?
            def init_fn(env, enable_render=enable_render):
                # setup rendering
                # video_wrapper
                assert isinstance(env.env, VideoRecordingWrapper)
                env.env.video_recoder.stop()
                env.env.file_path = None
                if enable_render:
                    filename = pathlib.Path(output_dir).joinpath(
                        "media", wv.util.generate_id() + ".mp4"
                    )
                    filename.parent.mkdir(parents=False, exist_ok=True)
                    filename = str(filename)
                    env.env.file_path = filename

                # switch to seed reset
                assert isinstance(env.env.env, RobomimicImageWrapper)
                env.env.env.init_state = None

            env_seeds.append(seed)
            env_prefixs.append("test/")
            env_init_fn_dills.append(dill.dumps(init_fn))

        # NOTE: Important to disable autoreset mode, otherwise seed is not correct in subsequent runs
        env = CustomAsyncVectorEnv(
            env_fns,
            dummy_env_fn=dummy_env_fn,
            context="spawn",
            shared_memory=True,
            autoreset_mode=gym.vector.AutoresetMode.DISABLED,
        )

        self.image_transforms = (
            CenterCrop(crop_shape) if crop_shape is not None else nn.Identity()
        )

        self.env_meta = env_meta
        self.env = env
        self.env_fns = env_fns
        self.env_seeds = env_seeds
        self.env_prefixs = env_prefixs
        self.env_init_fn_dills = env_init_fn_dills
        self.fps = fps
        self.crf = crf
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_steps = max_steps
        self.rotation_transformer = rotation_transformer
        self.abs_action = abs_action
        self.tqdm_interval_sec = tqdm_interval_sec
        self.shape_meta = shape_meta
        self.coupling = coupling
        self.action_0_as_obs = action_0_as_obs
        self.use_amp = use_amp

    def run(self, policy: BasePolicy):
        device = policy.device
        dtype = policy.dtype
        env = self.env

        # plan for rollout
        n_envs = len(self.env_fns)
        n_inits = len(self.env_init_fn_dills)
        n_chunks = math.ceil(n_inits / n_envs)

        # allocate data
        all_video_paths = [None] * n_inits
        all_rewards = [None] * n_inits
        all_timings_ms = np.zeros(n_inits)
        all_transport = [[] for _ in range(n_inits)]
        all_straightness = [[] for _ in range(n_inits)]
        all_transport_standardized = [[] for _ in range(n_inits)]
        all_straightness_standardized = [[] for _ in range(n_inits)]
        all_actions = [[] for _ in range(n_inits)]
        all_state = [[] for _ in range(n_inits)]

        if self.abs_action:
            self.obs_to_action_rotation_transformer = RotationTransformer(
                from_rep="quaternion", to_rep="rotation_6d"
            )
        else:
            self.obs_to_action_rotation_transformer = RotationTransformer(
                from_rep="quaternion", to_rep="axis_angle"
            )

        self.to_action_correction = np.array(
            [np.sqrt(2) / 2, 0, 0, -np.sqrt(2) / 2], dtype=np.float32
        )

        if env.action_space.shape[-1] > 10:
            is_dual_arm = True
        else:
            is_dual_arm = False

        cond_obs_keys = []
        for key, attr in self.shape_meta["obs"].items():
            dtype = attr.get("type", "low_dim")
            if dtype == "rgb" or dtype == "low_dim":
                cond_obs_keys.append(key)
            elif dtype == "action_0" and (
                self.coupling is None or self.action_0_as_obs
            ):
                cond_obs_keys.append(key)

        for chunk_idx in range(n_chunks):
            start = chunk_idx * n_envs
            end = min(n_inits, start + n_envs)
            this_global_slice = slice(start, end)
            this_n_active_envs = end - start
            this_local_slice = slice(0, this_n_active_envs)

            this_init_fns = self.env_init_fn_dills[this_global_slice]
            this_seeds = self.env_seeds[this_global_slice]
            n_diff = n_envs - len(this_init_fns)
            if n_diff > 0:
                # does not affect results, but incurs unnecessary computation
                print(
                    "INFO: n_envs not a divsor of total environments, duplicating the first one"
                )
                this_init_fns.extend([self.env_init_fn_dills[0]] * n_diff)
                this_seeds.extend([self.env_seeds[0]] * n_diff)
            assert len(this_init_fns) == n_envs

            # init envs
            env.call_each("run_dill_function", args_list=[(x,) for x in this_init_fns])

            # start rollout
            collector = Collector()
            collector.reset()
            obs, info = env.reset(seed=this_seeds)
            policy.reset()

            env_name = self.env_meta["env_name"]
            pbar = tqdm.tqdm(
                total=self.max_steps,
                desc=f"Eval {env_name}Image {chunk_idx+1}/{n_chunks}",
                leave=False,
                mininterval=self.tqdm_interval_sec,
            )

            done = False

            obs_slice = slice(-self.n_obs_steps, None)

            local_timings_ms = []

            # 2. Create CUDA event objects for accurate timing
            if device.type == "cuda":
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)

            while not done:

                obs_action = _obs_to_action(
                    obs,
                    abs_action=self.abs_action,
                    rotation_transformer=self.obs_to_action_rotation_transformer,
                    to_action_correction=self.to_action_correction,
                )
                # create obs dict
                if self.coupling:
                    np_obs_dict = {
                        "obs": {key: obs[key][:, obs_slice] for key in cond_obs_keys},
                        "action_0": self.coupling(obs_action),
                    }
                else:
                    np_obs_dict = {
                        "obs": {key: obs[key][:, obs_slice] for key in cond_obs_keys},
                    }
                # device transfer
                obs_dict = dict_apply(
                    np_obs_dict,
                    lambda x: torch.from_numpy(x.astype(np.float32)).to(device=device),
                )

                for key, item in self.shape_meta["obs"].items():
                    dtype = item.get("type", "low_dim")
                    if dtype == "rgb":
                        obs_dict["obs"][key] = self.image_transforms(
                            obs_dict["obs"][key]
                        )

                # run policy
                collector.reset()
                with (
                    torch.inference_mode(),
                    (
                        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
                        if device.type == "cuda" and self.use_amp
                        else nullcontext()
                    ),
                ):
                    if device.type == "cuda":
                        start_event.record()

                    action_dict = policy.predict_action(obs_dict, collector)

                    if device.type == "cuda":
                        end_event.record()
                        torch.cuda.synchronize()  # Wait for the event recording to finish
                        local_timings_ms.append(start_event.elapsed_time(end_event))

                # device_transfer
                np_action_dict = dict_apply(
                    action_dict, lambda x: x.detach().to("cpu").numpy()
                )

                action = np_action_dict["action"]
                if not np.all(np.isfinite(action)):
                    print(action)
                    raise RuntimeError("Nan or Inf action")

                # step env
                env_action = action
                if self.abs_action:
                    env_action = self.undo_transform_action(action)

                transport, straightness, transport_standardized, straightness_standardized = compute_transport(
                    collector,
                    policy.normalizer["action"].unnormalize,
                    self.undo_transform_action,
                )

                for local_i, global_i in enumerate(
                    range(this_global_slice.start, this_global_slice.stop)
                ):
                    all_straightness[global_i].append(straightness[local_i].numpy())
                    all_transport[global_i].append(transport[local_i].numpy())
                    all_straightness_standardized[global_i].append(straightness_standardized[local_i].numpy())
                    all_transport_standardized[global_i].append(transport_standardized[local_i].numpy())
                    all_actions[global_i].append(env_action[local_i])
                    all_state[global_i].append(
                        obs_action[:, -self.n_action_steps :][local_i]
                    )

                obs, reward, terminated, truncated, info = env.step(env_action)
                done = np.all(terminated | truncated)

                # update pbar
                pbar.update(action.shape[1])
            pbar.close()

            if local_timings_ms:
                avg_time_ms = np.mean(local_timings_ms)
                all_timings_ms[this_global_slice] = avg_time_ms

            # collect data for this round
            all_video_paths[this_global_slice] = env.render()[this_local_slice]
            all_rewards[this_global_slice] = env.call("get_attr", "reward")[
                this_local_slice
            ]

        # clear out video buffer
        _ = env.reset()

        # log
        max_rewards = collections.defaultdict(list)
        timings = collections.defaultdict(list)
        tranports = collections.defaultdict(list)
        straightness = collections.defaultdict(list)
        tranports_standardized = collections.defaultdict(list)
        straightness_standardized = collections.defaultdict(list)
        jerks = collections.defaultdict(list)
        consistency_ratios = collections.defaultdict(list)
        jerks_state = collections.defaultdict(list)
        consistency_ratios_state = collections.defaultdict(list)
        log_data = dict()
        for i in range(n_inits):
            seed = self.env_seeds[i]
            prefix = self.env_prefixs[i]
            max_reward = np.max(all_rewards[i])
            max_rewards[prefix].append(max_reward)
            log_data[prefix + f"sim_max_reward_{seed}"] = max_reward

            s = float(np.mean(all_straightness[i]))
            straightness[prefix].append(all_straightness[i])
            log_data[prefix + f"sim_mean_straightness_{seed}"] = s

            s = float(np.mean(all_straightness_standardized[i]))
            straightness_standardized[prefix].append(all_straightness_standardized[i])
            log_data[prefix + f"sim_mean_straightness_standardized_{seed}"] = s

            timings[prefix].append(all_timings_ms[i])
            mean_transport = np.mean(all_transport[i])
            tranports[prefix].append(all_transport[i])
            log_data[prefix + f"sim_transport_{seed}"] = float(mean_transport)

            mean_transport_standardized = np.mean(all_transport_standardized[i])
            tranports_standardized[prefix].append(all_transport_standardized[i])
            log_data[prefix + f"sim_transport_standardized_{seed}"] = float(mean_transport_standardized)

            actions = np.array(all_actions[i])
            jerk, consistency_ratio = compute_trajectory_metrics(actions)
            jerks[prefix].append(jerk)
            log_data[prefix + f"sim_jerk_{seed}"] = jerk

            consistency_ratios[prefix].append(consistency_ratio)
            log_data[prefix + f"sim_consistency_ratio_{seed}"] = consistency_ratio

            states = np.array(all_state[i])
            jerk, consistency_ratio = compute_trajectory_metrics(states)
            jerks_state[prefix].append(jerk)
            log_data[prefix + f"sim_jerk_state_{seed}"] = jerk

            consistency_ratios_state[prefix].append(consistency_ratio)
            log_data[prefix + f"sim_consistency_ratio_state_{seed}"] = consistency_ratio

            # visualize sim
            video_path = all_video_paths[i]
            if video_path is not None:
                sim_video = wandb.Video(video_path, format="mp4")
                log_data[prefix + f"sim_video_{seed}"] = sim_video

        # log aggregate metrics
        for prefix, value in max_rewards.items():
            name = prefix + "mean_score"
            value = np.mean(value)
            log_data[name] = value

        for prefix, value in timings.items():
            name = prefix + "pred_time_ms"
            value = np.mean(value)
            log_data[name] = value

        for prefix, value in tranports.items():
            name = prefix + "mean_transport"
            mean_value = np.mean(value)
            log_data[name] = float(mean_value)
            std_dev = np.std(value)
            log_data[prefix + "std_transport"] = float(std_dev)

        for prefix, value in straightness.items():
            name = prefix + "mean_straightness"
            mean_value = np.mean(value)
            log_data[name] = float(mean_value)
            std_dev = np.std(value)
            log_data[prefix + "std_straightness"] = float(std_dev)

        for prefix, value in tranports_standardized.items():
            name = prefix + "mean_transport_standardized"
            mean_value = np.mean(value)
            log_data[name] = float(mean_value)
            std_dev = np.std(value)
            log_data[prefix + "std_transport_standardized"] = float(std_dev)

        for prefix, value in straightness_standardized.items():
            name = prefix + "mean_straightness_standardized"
            mean_value = np.mean(value)
            log_data[name] = float(mean_value)
            std_dev = np.std(value)
            log_data[prefix + "std_straightness_standardized"] = float(std_dev)

        for prefix, value in jerks.items():
            name = prefix + "mean_jerk"
            value = np.mean(value)
            log_data[name] = float(value)

        for prefix, value in consistency_ratios.items():
            name = prefix + "mean_consistency_ratio"
            value = np.mean(value)
            log_data[name] = float(value)

        for prefix, value in jerks_state.items():
            name = prefix + "mean_jerk_state"
            value = np.mean(value)
            log_data[name] = float(value)

        for prefix, value in consistency_ratios_state.items():
            name = prefix + "mean_consistency_ratio_state"
            value = np.mean(value)
            log_data[name] = float(value)

        # WARN: remove after use
        # actions_array = np.array(all_actions)
        # np.save("gen_actions.npy", actions_array)
        # states_array = np.array(all_state)
        # np.save("states.npy", states_array)

        return log_data

    def close(self):
        self.env.close(timeout=5)

    def undo_transform_action(self, action):
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            # dual arm
            action = action.reshape(-1, 2, 10)

        d_rot = action.shape[-1] - 4
        pos = action[..., :3]
        rot = action[..., 3 : 3 + d_rot]
        gripper = action[..., [-1]]
        rot = self.rotation_transformer.inverse(rot)
        uaction = np.concatenate([pos, rot, gripper], axis=-1)

        if raw_shape[-1] == 20:
            # dual arm
            uaction = uaction.reshape(*raw_shape[:-1], 14)

        return uaction
