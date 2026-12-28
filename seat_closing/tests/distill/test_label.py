"""chunk slot -> TCP7 label: units, frames, the common scale, and that the vendored adapter executes it as meant."""
import math

import pytest
import torch

from lerobot_benchmark.distill.expert import tcp7_label
from lerobot_benchmark.paths import ensure_sd_v2_on_path

ensure_sd_v2_on_path()
from toilet_seat_rl.tcp_control import DEFAULT_URDF, rotation_matrix  # noqa: E402
from toilet_seat_rl.tcp_nullspace import TCPNullspaceActionAdapter  # noqa: E402

STEP, TURN = 0.01, 0.08                     # the adapter's translation_step [m] and rotation_step [rad]
SD_RIGHT = [math.radians(v) for v in (-104.7, -37.7, -313.3, 60.2, 81.3, 67.9, 10.8)]


def pose(position=(0.0, 0.0, 0.0), rotvec=(0.0, 0.0, 0.0)) -> torch.Tensor:
    T = torch.eye(4)
    T[:3, :3] = rotation_matrix(torch.tensor([rotvec], dtype=torch.float32))[0]
    T[:3, 3] = torch.tensor(position)
    return T[None]


def test_a_target_at_the_current_pose_is_the_zero_action():
    now = pose((0.4, -0.1, 0.9), (0.3, -0.2, 0.5))
    assert torch.allclose(tcp7_label(now, now.clone(), STEP, TURN), torch.zeros(1, 7), atol=1e-6)


def test_translation_is_in_units_of_the_adapter_step():
    now = pose((0.4, -0.1, 0.9), (0.3, -0.2, 0.5))
    target = now.clone()
    target[0, :3, 3] += torch.tensor([0.005, 0.0, -0.002])
    label = tcp7_label(now, target, STEP, TURN)
    assert torch.allclose(label[0], torch.tensor([0.5, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0]), atol=1e-4)


def test_rotation_is_the_rotation_vector_in_the_base_frame():
    now = pose((0.4, -0.1, 0.9), (0.3, -0.2, 0.5))
    target = now.clone()
    target[0, :3, :3] = rotation_matrix(torch.tensor([[0.0, 0.0, 0.04]]))[0] @ now[0, :3, :3]   # 0.04 rad about base z
    label = tcp7_label(now, target, STEP, TURN)
    assert torch.allclose(label[0], torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0]), atol=1e-4)


def test_a_far_target_is_scaled_by_one_factor_and_keeps_its_direction():
    now = pose((0.4, -0.1, 0.9))
    target = now.clone()
    target[0, :3, 3] += torch.tensor([0.03, 0.04, 0.0])                                        # 5 cm
    target[0, :3, :3] = rotation_matrix(torch.tensor([[0.0, 0.0, 0.04]]))[0]
    label = tcp7_label(now, target, STEP, TURN)
    # raw: translation norm 5 steps, rotation norm 0.5 steps -> everything divided by 5
    assert torch.allclose(label[0], torch.tensor([0.6, 0.8, 0.0, 0.0, 0.0, 0.1, 0.0]), atol=1e-4)
    assert float(label[0, :3].norm()) == pytest.approx(1.0, abs=1e-5) and float(label[0, 6]) == 0.0
    turn = now.clone()                                                                         # rotation is the larger part
    turn[0, :3, :3] = rotation_matrix(torch.tensor([[0.0, 0.32, 0.0]]))[0]
    turn[0, :3, 3] += torch.tensor([0.02, 0.0, 0.0])
    label = tcp7_label(now, turn, STEP, TURN)
    assert torch.allclose(label[0], torch.tensor([0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), atol=1e-4)


@pytest.mark.skipif(not DEFAULT_URDF.exists(), reason="the vendored arm URDF is not on this machine")
def test_the_adapter_executes_the_label_toward_the_target():
    adapter = TCPNullspaceActionAdapter(device="cpu")
    q = torch.tensor([SD_RIGHT])
    now = adapter.pose(q)
    target = now.clone()
    target[0, :3, 3] += torch.tensor([0.004, -0.003, 0.002])
    label = tcp7_label(now, target, adapter.translation_step, adapter.rotation_step)
    assert float(label[0, :3].norm()) < 1.0                    # within one step: nothing for the adapter to cap
    command = adapter.delta_action(q, label) * adapter.joint_delta
    after = adapter.pose(q + command)
    wanted = target[0, :3, 3] - now[0, :3, 3]
    moved = after[0, :3, 3] - now[0, :3, 3]
    cosine = float(torch.dot(wanted, moved) / (wanted.norm() * moved.norm()))
    assert cosine > 0.98 and float((target[0, :3, 3] - after[0, :3, 3]).norm()) < 0.3 * float(wanted.norm())
    # the zero nullspace label is the TCP6 command of the same adapter
    six = super(TCPNullspaceActionAdapter, adapter).delta_action(q, label[:, :6])
    assert torch.allclose(adapter.delta_action(q, label), six, atol=1e-6)
    # a saturated label still points at the target after the adapter's own caps
    far = now.clone()
    far[0, :3, 3] += torch.tensor([0.08, -0.06, 0.04])
    label = tcp7_label(now, far, adapter.translation_step, adapter.rotation_step)
    moved = adapter.pose(q + adapter.delta_action(q, label) * adapter.joint_delta)[0, :3, 3] - now[0, :3, 3]
    wanted = far[0, :3, 3] - now[0, :3, 3]
    assert float(torch.dot(wanted, moved) / (wanted.norm() * moved.norm())) > 0.98
    assert float(moved.norm()) <= 0.15 / 15 + 1e-6             # the contract's commanded tip-speed cap
