import numpy as np
import numpy.testing as npt
import pytest

from temporal_policy.common.replay_buffer import ReplayBuffer
from temporal_policy.common.sampler import SequenceOffsetSampler, SequenceSampler


@pytest.fixture
def replay_buffer():
    replay_buffer = ReplayBuffer.create_empty_numpy()

    n_episodes = 10
    horizon = 16
    for i in range(n_episodes):
        episode_length = horizon + i

        action = np.arange(episode_length)
        obs = np.arange(episode_length)
        img = np.arange(episode_length)

        episode_data = {"action": action, "obs": obs, "img": img}
        replay_buffer.add_episode(episode_data)
    return replay_buffer


def test_offsets(replay_buffer):

    horizon = 16

    sampler = SequenceOffsetSampler(
        replay_buffer, horizon, 0, horizon - 1, key_offsets={"obs": horizon - 1}
    )

    data_s = sampler.sample_sequence(0)

    expected = {"action": np.arange(horizon), "obs": np.zeros(horizon)}

    for key in expected:
        npt.assert_array_equal(data_s[key], expected[key])


def test_with_seq_sampler(replay_buffer):

    horizon = 16
    offset_sampler = SequenceOffsetSampler(
        replay_buffer, horizon, horizon - 1, horizon - 1
    )
    seq_sampler = SequenceSampler(replay_buffer, horizon, horizon - 1, horizon - 1)

    for i in range(10):
        offset = offset_sampler.sample_sequence(i)
        sequence = seq_sampler.sample_sequence(i)

        for key in offset.keys():
            npt.assert_array_equal(offset[key], sequence[key])


# test to observe values, toggle comment to see values
def test_default_setup(replay_buffer):
    n_obs = 2
    horizon = 8
    seq_sampler = SequenceOffsetSampler(
        replay_buffer=replay_buffer,
        sequence_length=horizon,
        pad_before=0,
        pad_after=horizon - 1,
        key_offsets={"obs": horizon-n_obs, "img": 0},
        key_first_k={"img": n_obs},
    )
    data = seq_sampler.sample_sequence(30)
    T_slice = slice(n_obs)
    print(data["img"][T_slice])
    print(data)
