from typing import Dict, List, Optional

import numba
import numpy as np

from temporal_policy.common.replay_buffer import ReplayBuffer


@numba.jit(nopython=True)
def create_indices(
    episode_ends: np.ndarray,
    sequence_length: int,
    episode_mask: np.ndarray,
    pad_before: int = 0,
    pad_after: int = 0,
    debug: bool = True,
) -> np.ndarray:
    assert episode_mask.shape == episode_ends.shape
    pad_before = min(max(pad_before, 0), sequence_length - 1)

    # removing this constraint, pad after can be negative
    # pad_after = min(max(pad_after, 0), sequence_length - 1)

    indices = list()
    for i in range(len(episode_ends)):
        if not episode_mask[i]:
            # skip episode
            continue
        start_idx = 0
        if i > 0:
            start_idx = episode_ends[i - 1]
        end_idx = episode_ends[i]
        episode_length = end_idx - start_idx

        min_start = -pad_before
        max_start = episode_length - sequence_length + pad_after

        # range stops one idx before end
        for idx in range(min_start, max_start + 1):
            buffer_start_idx = max(idx, 0) + start_idx
            buffer_end_idx = min(idx + sequence_length, episode_length) + start_idx
            start_offset = buffer_start_idx - (idx + start_idx)
            end_offset = (idx + sequence_length + start_idx) - buffer_end_idx
            sample_start_idx = 0 + start_offset
            sample_end_idx = sequence_length - end_offset
            if debug:
                assert start_offset >= 0
                assert end_offset >= 0
                assert (sample_end_idx - sample_start_idx) == (
                    buffer_end_idx - buffer_start_idx
                )
            indices.append(
                [buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx]
            )
    indices = np.array(indices)
    return indices


def get_val_mask(n_episodes, val_ratio, seed=0):
    val_mask = np.zeros(n_episodes, dtype=bool)
    if val_ratio <= 0:
        return val_mask

    # have at least 1 episode for validation, and at least 1 episode for train
    n_val = min(max(1, round(n_episodes * val_ratio)), n_episodes - 1)
    rng = np.random.default_rng(seed=seed)
    val_idxs = rng.choice(n_episodes, size=n_val, replace=False)
    val_mask[val_idxs] = True
    return val_mask


def downsample_mask(mask, max_n, seed=0):
    # subsample training data
    train_mask = mask
    if (max_n is not None) and (np.sum(train_mask) > max_n):
        n_train = int(max_n)
        curr_train_idxs = np.nonzero(train_mask)[0]
        rng = np.random.default_rng(seed=seed)
        train_idxs_idx = rng.choice(len(curr_train_idxs), size=n_train, replace=False)
        train_idxs = curr_train_idxs[train_idxs_idx]
        train_mask = np.zeros_like(train_mask)
        train_mask[train_idxs] = True
        assert np.sum(train_mask) == n_train
    return train_mask


class SequenceSampler:
    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        sequence_length: int,
        pad_before: int = 0,
        pad_after: int = 0,
        keys: Optional[List] = None,
        key_first_k: Optional[Dict[str, int]] = None,
        episode_mask: Optional[np.ndarray] = None,
    ):
        """
        key_first_k: dict str: int
            Only take first k data from these keys (to improve perf)
        """
        print(
            "\033[31m Likely want to use SequenceOffsetSampler since action start position has been adjusted\033[0m"
        )

        assert sequence_length >= 1
        if keys is None:
            keys = list(replay_buffer.keys())

        if key_first_k is None:
            key_first_k = {}

        episode_ends = replay_buffer.episode_ends[:]
        if episode_mask is None:
            episode_mask = np.ones(episode_ends.shape, dtype=bool)

        if np.any(episode_mask):
            indices = create_indices(
                episode_ends,
                sequence_length=sequence_length,
                pad_before=pad_before,
                pad_after=pad_after,
                episode_mask=episode_mask,
            )
        else:
            indices = np.zeros((0, 4), dtype=np.int64)

        # (buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx)
        self.indices = indices
        self.keys = list(keys)  # prevent OmegaConf list performance problem
        self.sequence_length = sequence_length
        self.replay_buffer = replay_buffer
        self.key_first_k = key_first_k

    def __len__(self):
        return len(self.indices)

    def sample_sequence(self, idx):
        buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = (
            self.indices[idx]
        )
        result = dict()
        for key in self.keys:
            input_arr = self.replay_buffer[key]
            # performance optimization, avoid small allocation if possible
            if key not in self.key_first_k:
                sample = input_arr[buffer_start_idx:buffer_end_idx]
            else:
                # performance optimization, only load used obs steps
                n_data = buffer_end_idx - buffer_start_idx
                k_data = min(self.key_first_k[key], n_data)
                sample = np.zeros(
                    (n_data,) + input_arr.shape[1:], dtype=input_arr.dtype
                )
                sample[:k_data] = input_arr[
                    buffer_start_idx : buffer_start_idx + k_data
                ]
            data = sample
            if (sample_start_idx > 0) or (sample_end_idx < self.sequence_length):
                data = np.zeros(
                    shape=(self.sequence_length,) + input_arr.shape[1:],
                    dtype=input_arr.dtype,
                )
                if sample_start_idx > 0:
                    data[:sample_start_idx] = sample[0]
                if sample_end_idx < self.sequence_length:
                    data[sample_end_idx:] = sample[-1]
                data[sample_start_idx:sample_end_idx] = sample
            result[key] = data
        return result


class SequenceOffsetSampler:
    """
    Same as SequenceSampler but provide offsets per key.
    Note that the offset is relative to the padding ie it is added to pad_before and subtracted from pad_after

    """

    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        sequence_length: int,
        pad_before: int = 0,
        pad_after: int = 0,
        keys: Optional[List] = None,
        key_first_k: Optional[Dict[str, int]] = None,
        key_offsets: Optional[Dict[str, int]] = None,
        episode_mask: Optional[np.ndarray] = None,
    ):
        """
        key_first_k: dict str: int
            Only take first k data from these keys (to improve perf)
        """

        assert sequence_length >= 1
        if keys is None:
            keys = list(replay_buffer.keys())

        if key_first_k is None:
            key_first_k = {}

        if key_offsets is None:
            key_offsets = {}

        episode_ends = replay_buffer.episode_ends[:]
        if episode_mask is None:
            episode_mask = np.ones(episode_ends.shape, dtype=bool)

        indices = dict()
        for key in keys:
            if np.any(episode_mask):
                offset = 0
                if key in key_offsets:
                    offset = key_offsets[key]

                indices[key] = create_indices(
                    episode_ends,
                    sequence_length=sequence_length,
                    pad_before=pad_before + offset,
                    pad_after=pad_after - offset,
                    episode_mask=episode_mask,
                )
            else:
                indices[key] = np.zeros((0, 4), dtype=np.int64)

        ref_len = len(indices[keys[0]])
        for key in keys:
            assert ref_len == len(indices[key]), f"{ref_len}, vs {len(indices[key])}"

        # (buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx)
        self.indices = indices
        self.keys = list(keys)  # prevent OmegaConf list performance problem
        self.sequence_length = sequence_length
        self.replay_buffer = replay_buffer
        self.key_first_k = key_first_k
        self.key_offsets = key_offsets

    def __len__(self):
        return len(self.indices[self.keys[0]])

    def sample_sequence(self, idx):
        result = dict()
        for key in self.keys:
            buffer_start_idx, buffer_end_idx, sample_start_idx, sample_end_idx = (
                self.indices[key][idx]
            )
            input_arr = self.replay_buffer[key]
            n_data = buffer_end_idx - buffer_start_idx
            k_data = self.key_first_k.get(key, n_data)
            n_to_copy = min(k_data, n_data)
            
            k_dest = self.key_first_k.get(key, self.sequence_length)
            n_dest = min(k_dest, self.sequence_length)

            source_slice = slice(buffer_start_idx, buffer_start_idx + n_to_copy)

            is_padding_needed = (sample_start_idx > 0) or (sample_end_idx < self.sequence_length and n_dest > n_to_copy)

            if not is_padding_needed:
                data = input_arr[source_slice]
            else:
                shape = (self.sequence_length,) + input_arr.shape[1:]
                data = np.zeros(shape, dtype=input_arr.dtype)

                dest_slice = slice(sample_start_idx, sample_start_idx + n_to_copy)
                data[dest_slice] = input_arr[source_slice]

                if sample_start_idx > 0:
                    data[:sample_start_idx] = data[sample_start_idx]
                if sample_end_idx < self.sequence_length:
                    last_valid_idx = sample_start_idx + n_to_copy - 1
                    data[sample_end_idx:] = data[last_valid_idx]

            result[key] = data[:n_dest]

        return result
