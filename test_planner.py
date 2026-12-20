"""Checks of the attngraph step on the shipped checkpoints."""

import math

import numpy as np
import planner


def _features(peds: np.ndarray) -> dict:
    return {
        "robot_pose": np.array([0.0, 0.0, 0.0]),
        "robot_state": np.zeros(6),
        "goal_pose": np.array([4.0, 0.0, 0.0]),
        "pedestrians": peds,
    }


def test_full_crowd_out_of_sensor_range_steps() -> None:
    peds = np.array([[i, 10.0 + i, 10.0, 0.0, 0.0] for i in range(planner._MAX_HUMAN_NUM)], dtype=np.float32)
    planner.on_reset("e1", None)
    for _ in range(planner._OBS_SEQ_LEN + 1):
        action = planner.step(_features(peds))
    assert len(action) == 2
    assert all(math.isfinite(v) for v in action)


def test_nearest_pedestrians_take_the_slots_in_a_crowd_over_capacity() -> None:
    near = [[i, 2.0 + 0.1 * i, 3.0, 0.0, 0.0] for i in range(planner._MAX_HUMAN_NUM)]
    peds = np.array([*near, [99, 1.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    planner.on_reset("e1", None)
    planner.step(_features(peds))
    assert 99 in planner._ped_id_slot
    assert len(planner._ped_id_slot) == planner._MAX_HUMAN_NUM


def test_pedestrians_outside_sensor_range_act_as_an_empty_crowd() -> None:
    far = np.array([[0, 9.0, 0.0, 0.0, 0.0], [1, 0.0, -12.0, 0.0, 0.0]], dtype=np.float32)
    planner.on_reset("e1", None)
    with_far = planner.step(_features(far))
    planner.on_reset("e1", None)
    empty = planner.step(_features(np.zeros((0, 5), dtype=np.float32)))
    assert with_far == empty


def test_slot_of_a_pedestrian_out_of_range_is_kept_while_its_history_lasts() -> None:
    near = np.array([[7, 2.0, 2.0, 0.0, 0.0]], dtype=np.float32)
    gone = np.zeros((0, 5), dtype=np.float32)
    planner.on_reset("e1", None)
    planner.step(_features(near))
    slot = planner._ped_id_slot[7]
    for _ in range(planner._OBS_SEQ_LEN - 1):
        planner.step(_features(gone))
        assert planner._ped_id_slot[7] == slot
    planner.step(_features(gone))
    assert 7 not in planner._ped_id_slot
