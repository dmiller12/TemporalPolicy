import pytest
import numpy as np
from numpy.testing import assert_allclose


from temporal_policy.common.trajectory_interpolator import JointCubicTrajectoryInterpolator

def test_schedule_waypoint_standard_append():
    """
    Verifies that if the current time is past the end of the existing queue,
    the new waypoint is cleanly appended without altering historical data.
    """
    times = np.array([0.0, 1.0])
    values = np.array([[0.0], [10.0]])
    interp = JointCubicTrajectoryInterpolator(times, values)

    curr_time = 1.5  # Policy is running late, queue is already exhausted
    new_target = np.array([20.0])
    max_speeds = np.array([20.0])  

    new_interp = interp.schedule_waypoint(
        value=new_target,
        time=2.0,
        curr_time=curr_time,
        max_speed=max_speeds
    )

    # It must anchor the start of the new motion to curr_time (1.5)
    assert new_interp.times[-2] == curr_time
    # It must hold the final value of the old queue until curr_time
    assert_allclose(new_interp(curr_time), [10.0])
    # The new target is achieved at the end
    assert_allclose(new_interp.values[-1], new_target)


def test_schedule_waypoint_receding_horizon_splice():
    """
    The core diffusion policy use case:
    Verifies that scheduling a waypoint in the middle of an executing queue 
    correctly trims the obsolete future and splices the new trajectory 
    smoothly onto the current state.
    """
    times = np.array([0.0, 1.0, 2.0, 3.0])
    values = np.array([[0.0], [10.0], [20.0], [30.0]])
    interp = JointCubicTrajectoryInterpolator(times, values)

    curr_time = 1.5  # We are halfway through the queue
    new_target = np.array([-5.0])
    max_speeds = np.array([50.0]) # Fast enough to not throttle the requested time

    # We schedule a new waypoint without a last_waypoint_time, forcing it 
    # to splice exactly at curr_time.
    new_interp = interp.schedule_waypoint(
        value=new_target,
        time=2.5,
        curr_time=curr_time,
        max_speed=max_speeds
    )

    # 1. Obsolete future (2.0 and 3.0) MUST be purged
    assert not any(t > curr_time for t in new_interp.times[:-1])
    
    # 2. The new splice boundary must be injected at exactly 1.5
    assert new_interp.times[-2] == curr_time
    
    # 3. The position at the splice must exactly match the original trajectory
    # At t=1.5, halfway between 10.0 and 20.0, it should be 15.0
    assert_allclose(new_interp(curr_time), [15.0])
    
    # 4. The new target must be appended after the splice
    assert new_interp.times[-1] == 2.5
    assert_allclose(new_interp.values[-1], new_target)


def test_schedule_waypoint_ignores_stale_commands():
    """
    Verifies that if a policy chunk requests a target time that has already 
    passed, the interpolator safely ignores it and returns the unmodified queue.
    """
    times = np.array([0.0, 1.0, 2.0])
    values = np.array([[0.0], [10.0], [20.0]])
    interp = JointCubicTrajectoryInterpolator(times, values)

    curr_time = 1.5
    stale_time = 1.0 # The requested execution time is in the past

    new_interp = interp.schedule_waypoint(
        value=np.array([50.0]),
        time=stale_time,
        curr_time=curr_time,
        max_speed=np.array([10.0])
    )

    # The interpolator must return itself unmodified
    assert id(new_interp) == id(interp)
    assert np.array_equal(new_interp.times, times)
    assert np.array_equal(new_interp.values, values)


def test_schedule_waypoint_max_speed_vectorized():
    """
    Proves that a slow joint will extend the duration of the entire motion 
    when scheduling a new point.
    """
    times = np.array([0.0])
    values = np.array([[0.0, 0.0]])
    interp = JointCubicTrajectoryInterpolator(times, values)

    target_pos = np.array([10.0, 1.0])
    max_speeds = np.array([5.0, 10.0]) # Joint 0 needs 2.0s, Joint 1 needs 0.1s

    new_interp = interp.schedule_waypoint(
        value=target_pos, 
        time=0.5, # Requesting completion in 0.5s (impossible for Joint 0)
        curr_time=0.0, 
        max_speed=max_speeds
    )

    # Duration must be stretched to 2.0s to protect Joint 0
    assert new_interp.times[-1] == 2.0
