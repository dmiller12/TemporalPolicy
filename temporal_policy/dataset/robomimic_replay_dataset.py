import concurrent.futures
import copy
import multiprocessing
import os
import shutil
from typing import Dict

import h5py
import numpy as np
import torch
import zarr
from filelock import FileLock
from tqdm import tqdm
from torchvision.transforms.v2 import RandomCrop, CenterCrop
import torch.nn as nn

from imagecodecs.numcodecs import Jpeg, register_codec
# from temporal_policy.codecs.imagecodecs_numcodecs import Jpeg, Blosc, register_codecs
from temporal_policy.common.normalize_util import (
    array_to_stats,
    get_identity_normalizer_from_stat,
    get_image_range_normalizer,
    get_range_normalizer_from_stat,
    robomimic_abs_action_only_dual_arm_normalizer_from_stat,
    robomimic_abs_action_only_normalizer_from_stat,
)
from temporal_policy.common.pytorch_util import dict_apply
from temporal_policy.common.replay_buffer import ReplayBuffer
from temporal_policy.common.sampler import SequenceOffsetSampler, get_val_mask
from temporal_policy.couplings.coupling import BaseCoupling
from temporal_policy.dataset.base_dataset import BaseDataset
from temporal_policy.model.common.normalizer import (
    LinearNormalizer,
    SingleFieldLinearNormalizer,
)
from temporal_policy.model.common.rotation_transformer import RotationTransformer

register_codec(Jpeg)


class RobomimicReplayDataset(BaseDataset):
    def __init__(
        self,
        shape_meta: dict,
        dataset_path: str,
        coupling: BaseCoupling,
        action_0_as_obs=False,
        horizon=1,
        n_obs_steps=None,
        n_action_steps: int = 1,
        abs_action=False,
        rotation_rep="rotation_6d",  # ignored when abs_action=False
        crop_shape=None,
        use_legacy_normalizer=False,
        use_cache=False,
        seed=42,
        val_ratio=0.0,
        n_episodes=None,
    ):
        rotation_transformer = RotationTransformer(
            from_rep="axis_angle", to_rep=rotation_rep
        )

        if abs_action:
            self.obs_to_action_rotation_transformer = RotationTransformer(
                from_rep="quaternion", to_rep="rotation_6d"
            )
        else:
            self.obs_to_action_rotation_transformer = RotationTransformer(
                from_rep="quaternion", to_rep="axis_angle"
            )

        
        self.to_action_correction = np.array([np.sqrt(2)/2, 0, 0, -np.sqrt(2)/2], dtype=np.float32)

        replay_buffer = None
        if use_cache:
            cache_zarr_path = dataset_path + ".zarr.zip"
            cache_lock_path = cache_zarr_path + ".lock"
            print("Acquiring lock on cache.")
            with FileLock(cache_lock_path):
                if not os.path.exists(cache_zarr_path):
                    # cache does not exists
                    try:
                        print("Cache does not exist. Creating!")
                        # store = zarr.DirectoryStore(cache_zarr_path)
                        replay_buffer = _convert_robomimic_to_replay(
                            store=zarr.MemoryStore(),
                            shape_meta=shape_meta,
                            dataset_path=dataset_path,
                            abs_action=abs_action,
                            rotation_transformer=rotation_transformer,
                            coupling=coupling,
                        )
                        print("Saving cache to disk.")
                        with zarr.ZipStore(cache_zarr_path) as zip_store:
                            replay_buffer.save_to_store(store=zip_store)
                    except Exception as e:
                        shutil.rmtree(cache_zarr_path)
                        raise e
                else:
                    print("Loading cached ReplayBuffer from Disk.")
                    with zarr.ZipStore(cache_zarr_path, mode="r") as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore()
                        )
                    print("Loaded!")
        else:
            replay_buffer = _convert_robomimic_to_replay(
                store=zarr.MemoryStore(),
                shape_meta=shape_meta,
                dataset_path=dataset_path,
                abs_action=abs_action,
                rotation_transformer=rotation_transformer,
                coupling=coupling,
            )

        if n_episodes is not None:
            assert n_episodes <= replay_buffer.n_episodes
            subset = ReplayBuffer.create_empty_zarr()
            rng = np.random.default_rng(seed=seed)
            indices = rng.choice(
                replay_buffer.n_episodes, size=n_episodes, replace=False
            )
            for idx in indices:
                episode = replay_buffer.get_episode(idx)
                subset.add_episode(episode)
            replay_buffer = subset

        rgb_keys = list()
        lowdim_keys = list()
        action_0_keys = list()
        obs_shape_meta = shape_meta["obs"]

        for key, attr in obs_shape_meta.items():
            key_type = attr.get("type", "low_dim")
            if key_type == "rgb":
                rgb_keys.append(key)
            elif key_type == "low_dim":
                lowdim_keys.append(key)
            elif key_type == "action_0":
                action_0_keys.append(key)

        # for key in rgb_keys:
        #     replay_buffer[key].compressor.numthreads=1
        key_offsets = dict()
        if coupling is None or action_0_as_obs:
            lowdim_keys = lowdim_keys + action_0_keys

        if coupling is None:
            action_0_keys = []

        key_first_k = dict()
        if n_obs_steps is not None:
            # only take first k obs from images
            for key in rgb_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps
                key_offsets[key] = 0

        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes, val_ratio=val_ratio, seed=seed
        )
        train_mask = ~val_mask

        for key in action_0_keys:
            key_offsets[key] = horizon - n_obs_steps
            if key in key_first_k:
                del key_first_k[key]

        sampler = SequenceOffsetSampler(
            replay_buffer=replay_buffer,
            sequence_length=horizon,
            pad_before=n_obs_steps - 1,
            pad_after=n_action_steps - 1,
            episode_mask=train_mask,
            key_offsets=key_offsets,
            key_first_k=key_first_k,
        )

        self.img_transforms = RandomCrop(crop_shape) if crop_shape is not None else nn.Identity()

        self.replay_buffer = replay_buffer
        self.sampler = sampler
        self.shape_meta = shape_meta
        self.rgb_keys = rgb_keys
        self.lowdim_keys = lowdim_keys
        self.action_0_keys = action_0_keys
        self.abs_action = abs_action
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.train_mask = train_mask
        self.horizon = horizon
        self.coupling = coupling
        self.key_offsets = key_offsets
        self.key_first_k = key_first_k
        self.use_legacy_normalizer = use_legacy_normalizer
        self.crop_shape = crop_shape

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceOffsetSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.n_obs_steps - 1,
            pad_after=self.n_action_steps - 1,
            key_offsets=self.key_offsets,
            key_first_k=self.key_first_k,
            episode_mask=~self.train_mask,
        )
        val_set.train_mask = ~self.train_mask
        val_set.img_transforms = CenterCrop(self.crop_shape) if self.crop_shape is not None else nn.Identity()
        return val_set

    def get_normalizer(self, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        # action
        stat = array_to_stats(self.replay_buffer["action"])
        if self.abs_action:
            if stat["mean"].shape[-1] > 10:
                # dual arm
                this_normalizer = (
                    robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat)
                )
            else:
                this_normalizer = robomimic_abs_action_only_normalizer_from_stat(stat)

            if self.use_legacy_normalizer:
                this_normalizer = normalizer_from_stat(stat)
        else:
            # already normalized
            this_normalizer = get_identity_normalizer_from_stat(stat)
        normalizer["action"] = this_normalizer

        action = copy.deepcopy(self.replay_buffer["action"])
        action[:, 9] = self.replay_buffer['robot0_gripper_qpos'][:, 0]
        if action.shape[-1] > 10:
            action[:, 19] = self.replay_buffer['robot1_gripper_qpos'][:, 0]
        stat = array_to_stats(action)
        if self.abs_action:
            if stat["mean"].shape[-1] > 10:
                # dual arm
                this_normalizer = (
                    robomimic_abs_action_only_dual_arm_normalizer_from_stat(stat, scale_gripper=True)
                )
            else:
                this_normalizer = robomimic_abs_action_only_normalizer_from_stat(stat, scale_gripper=True)

            if self.use_legacy_normalizer:
                this_normalizer = normalizer_from_stat(stat)
        else:
            # already normalized
            this_normalizer = get_identity_normalizer_from_stat(stat)
        normalizer["action_0"] = this_normalizer

        # obs
        normalizer_obs = LinearNormalizer()
        for key in self.lowdim_keys:
            stat = array_to_stats(self.replay_buffer[key])

            if key.endswith("pos"):
                this_normalizer = get_range_normalizer_from_stat(stat)
            elif key.endswith("quat"):
                # quaternion is in [-1,1] already
                this_normalizer = get_identity_normalizer_from_stat(stat)
            elif key.endswith("qpos"):
                this_normalizer = get_range_normalizer_from_stat(stat)
            else:
                this_normalizer = get_range_normalizer_from_stat(stat)
                print("Using default range normalize for key", key)
                # raise RuntimeError('unsupported')
            normalizer_obs[key] = this_normalizer

        # image
        for key in self.rgb_keys:
            normalizer_obs[key] = get_image_range_normalizer()
        normalizer["obs"] = normalizer_obs
        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.from_numpy(self.replay_buffer["action"])

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:

        data = self.sampler.sample_sequence(idx)

        # to save RAM, only return first n_obs_steps of OBS
        # since the rest will be discarded anyway.
        # when self.n_obs_steps is None
        # this slice does nothing (takes all)
        T_slice = slice(self.n_obs_steps)
        T_slice_action_0 = slice(-self.n_obs_steps, None)

        obs_dict = dict()
        for key in self.rgb_keys:
            img = torch.from_numpy(data[key][T_slice])
            img = torch.moveaxis(img, -1, 1)

            img = self.img_transforms(img)
            img = img.to(dtype=torch.float32) / 255.0

            obs_dict[key] = img
            del data[key]

        for key in self.lowdim_keys:
            if key in self.action_0_keys:
                obs_dict[key] = torch.from_numpy(data[key][T_slice_action_0])
            else:
                obs_dict[key] = torch.from_numpy(data[key][T_slice])

        torch_data = {
            "action": torch.from_numpy(data["action"])
        }

        if self.coupling:
            obs_action_dict = dict()
            for key in self.action_0_keys:
                obs_action_dict[key] = data[key]
                del data[key]
            obs_action = _obs_to_action(
                obs_action_dict,
                abs_action=self.abs_action,
                rotation_transformer=self.obs_to_action_rotation_transformer,
                to_action_correction=self.to_action_correction,
            )
            action_0 = self.coupling(obs_action)

            torch_data["action_0"] = torch.from_numpy(action_0)

        torch_data["obs"] = obs_dict
        return torch_data

import time

class Timer:
    """A simple context manager for timing code blocks."""
    def __init__(self, name: str):
        self.name = name
        self.start_time = None

    def __enter__(self):
        # Record the start time when entering the 'with' block
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Calculate and print the elapsed time when exiting the block
        elapsed_time = time.perf_counter() - self.start_time
        print(f"[{self.name}] executed in: {elapsed_time:.6f} seconds")

def quaternion_batch_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Performs a batch right multiply of quaternions: q_batch * q_single.
    real scalar first
    """
    # Decompose the batch of quaternions (q1)
    w1, x1, y1, z1 = q1.T
    
    # Decompose the single quaternion (q2)
    w2, x2, y2, z2 = q2

    # Perform the multiplication q1 * q2 using the standard formula
    # Note how the batch arrays (w1, x1, etc.) are on the left of the '*'
    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return np.stack([w, x, y, z], axis=-1)

def _obs_to_action(obs: Dict[str, torch.Tensor], abs_action, rotation_transformer, to_action_correction):

    is_dual_arm = False
    robot_keys = ["robot0"]  # order must match action
    for key in obs.keys():
        if "robot1" in key:
            is_dual_arm = True
            robot_keys.append("robot1")
            break

    obs_action_keys = ["eef_pos", "eef_quat", "gripper_qpos"]  # order must match action

    ordered_keys = [f"{rk}_{ok}" for rk in robot_keys for ok in obs_action_keys] 
    flatten_obs = np.concatenate([obs[key] for key in ordered_keys], axis=-1)
    if is_dual_arm:
        dual_arm_shape = flatten_obs.shape
        flatten_obs = flatten_obs.reshape(-1, 2, 9)

    raw_obs_action = flatten_obs

    pos = raw_obs_action[..., :3]
    rot_xyzw = raw_obs_action[..., 3:7]
    rot_wxyz = rot_xyzw[..., [3, 0, 1, 2]]
    orig_shape = rot_wxyz.shape

    # NOTE: somewhat a bug in panda arm. eef_quat wrt to different frame compared to orientation controller
    rot = quaternion_batch_multiply(rot_wxyz.reshape(-1, 4), to_action_correction).reshape(
        orig_shape
    )

    rot = rotation_transformer.forward(rot)
    gripper = raw_obs_action[..., 7:8]
    raw_obs_action = np.concatenate([pos, rot, gripper], axis=-1)
    if is_dual_arm:
        if abs_action:
            raw_obs_action = raw_obs_action.reshape(dual_arm_shape[:-1] + (20,))
        else:
            raw_obs_action = raw_obs_action.reshape(dual_arm_shape[:-1] + (14,))

    return raw_obs_action


def _convert_actions(raw_actions, abs_action, rotation_transformer):
    actions = raw_actions
    if abs_action:
        is_dual_arm = False
        if raw_actions.shape[-1] == 14:
            # dual arm
            raw_actions = raw_actions.reshape(-1, 2, 7)
            is_dual_arm = True

        pos = raw_actions[..., :3]
        rot = raw_actions[..., 3:6]
        gripper = raw_actions[..., 6:]
        rot = rotation_transformer.forward(rot)
        raw_actions = np.concatenate([pos, rot, gripper], axis=-1).astype(np.float32)

        if is_dual_arm:
            raw_actions = raw_actions.reshape(-1, 20)
        actions = raw_actions
    return actions


def _convert_robomimic_to_replay(
    store,
    shape_meta,
    dataset_path,
    abs_action,
    rotation_transformer,
    coupling=None,
    n_workers=None,
    max_inflight_tasks=None,
):
    if n_workers is None:
        n_workers = multiprocessing.cpu_count()
    if max_inflight_tasks is None:
        max_inflight_tasks = n_workers * 5

    # parse shape_meta
    rgb_keys = list()
    lowdim_keys = list()
    obs_action_keys = list()
    # construct compressors and chunks
    obs_shape_meta = shape_meta["obs"]
    for key, attr in obs_shape_meta.items():
        shape = attr["shape"]
        key_type = attr.get("type", "low_dim")
        if key_type == "rgb":
            rgb_keys.append(key)
        elif key_type == "low_dim":
            lowdim_keys.append(key)
        elif key_type == "action_0":
            obs_action_keys.append(key)

    if coupling is None:
        lowdim_keys = lowdim_keys + obs_action_keys
        obs_action_keys = []

    root = zarr.group(store)
    data_group = root.require_group("data", overwrite=True)
    meta_group = root.require_group("meta", overwrite=True)

    with h5py.File(dataset_path) as file:
        # count total steps
        demos = file["data"]
        episode_ends = list()
        prev_end = 0
        for i in range(len(demos)):
            demo = demos[f"demo_{i}"]
            episode_length = demo["actions"].shape[0]
            episode_end = prev_end + episode_length
            prev_end = episode_end
            episode_ends.append(episode_end)
        n_steps = episode_ends[-1]
        episode_starts = [0] + episode_ends[:-1]
        _ = meta_group.array(
            "episode_ends",
            episode_ends,
            dtype=np.int64,
            compressor=None,
            overwrite=True,
        )

        # save lowdim data
        for key in tqdm(
            lowdim_keys + obs_action_keys + ["action"], desc="Loading lowdim data"
        ):
            data_key = "obs/" + key
            if key == "action":
                data_key = "actions"
            this_data = list()
            for i in range(len(demos)):
                demo = demos[f"demo_{i}"]
                this_data.append(demo[data_key][:].astype(np.float32))
            this_data = np.concatenate(this_data, axis=0)
            if key == "action":
                this_data = _convert_actions(
                    raw_actions=this_data,
                    abs_action=abs_action,
                    rotation_transformer=rotation_transformer,
                )
                assert this_data.shape == (n_steps,) + tuple(
                    shape_meta["action"]["shape"]
                )
            elif key in lowdim_keys:
                assert this_data.shape == (n_steps,) + tuple(
                    shape_meta["obs"][key]["shape"]
                )
            elif key in obs_action_keys:
                assert this_data.shape == (n_steps,) + tuple(
                    shape_meta["obs"][key]["shape"]
                )

            _ = data_group.array(
                name=key,
                data=this_data,
                shape=this_data.shape,
                chunks=this_data.shape,
                compressor=None,
                dtype=this_data.dtype,
            )

        def img_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx):
            try:
                img = hdf5_arr[hdf5_idx]

                zarr_arr[zarr_idx] = img
                # make sure we can successfully decode
                _ = zarr_arr[zarr_idx]
                return True
            except Exception as e:
                print(e)
                return False

        with tqdm(
            total=n_steps * len(rgb_keys), desc="Loading image data", mininterval=1.0
        ) as pbar:
            # one chunk per thread, therefore no synchronization needed
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=n_workers
            ) as executor:
                futures = set()
                for key in rgb_keys:
                    data_key = "obs/" + key
                    shape = tuple(shape_meta["obs"][key]["shape"])
                    c, h, w = shape
                    # Changed away from JPEG. Resulted in segfaults on dataloader for some reason.
                    this_compressor = Jpeg(level=95)
                    img_arr = data_group.require_dataset(
                        name=key,
                        shape=(n_steps, h, w, c),
                        chunks=(1, h, w, c),
                        compressor=this_compressor,
                        dtype=np.uint8,
                    )
                    for episode_idx in range(len(demos)):
                        demo = demos[f"demo_{episode_idx}"]
                        hdf5_arr = demo["obs"][key]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                # limit number of inflight tasks
                                completed, futures = concurrent.futures.wait(
                                    futures,
                                    return_when=concurrent.futures.FIRST_COMPLETED,
                                )
                                for f in completed:
                                    if not f.result():
                                        raise RuntimeError("Failed to encode image!")
                                pbar.update(len(completed))

                            zarr_idx = episode_starts[episode_idx] + hdf5_idx
                            futures.add(
                                executor.submit(
                                    img_copy, img_arr, zarr_idx, hdf5_arr, hdf5_idx
                                )
                            )
                completed, futures = concurrent.futures.wait(futures)
                for f in completed:
                    if not f.result():
                        raise RuntimeError("Failed to encode image!")
                pbar.update(len(completed))

    replay_buffer = ReplayBuffer(root)
    return replay_buffer


def normalizer_from_stat(stat):
    max_abs = np.maximum(stat["max"].max(), np.abs(stat["min"]).max())
    scale = np.full_like(stat["max"], fill_value=1 / max_abs)
    offset = np.zeros_like(stat["max"])
    return SingleFieldLinearNormalizer.create_manual(
        scale=scale, offset=offset, input_stats_dict=stat
    )
