"""Layout of the 96-D privileged state of StallSeatTCP-v0 (obs_mode='state', collision_observations) and which of its
dimensions the DiT cannot read from its three images and camera orientation.

Geometric fields are in the robot root frame (`base_platform_base_link`). The layout itself is defined by the vendored
`_get_obs_extra` chain; `check()` compares it with a live env so a vendored change cannot go unnoticed.
"""
from __future__ import annotations

import torch

FIELDS: tuple[tuple[str, int], ...] = (
    ("qpos", 7), ("qvel", 7), ("tip_pos", 3), ("tip_rot6", 6), ("hinge_pos", 3), ("toilet_dir", 2), ("seat", 4),
    ("face_to_hook", 3), ("tip_to_seat", 1), ("blade_force", 1), ("seat_torque", 1), ("face_to_hook_lr", 6),
    ("toilet_geom", 14), ("stop_point", 3), ("stop_kind", 4), ("obstacle_point", 3), ("wall_point", 3), ("lag", 14),
    ("sd", 3), ("release_geometry", 8),
)
STATE_DIM = sum(size for _, size in FIELDS)
ACTION_DIM = 7

SLICES: dict[str, slice] = {}
_offset = 0
for _name, _size in FIELDS:
    SLICES[_name] = slice(_offset, _offset + _size)
    _offset += _size

# Per field: the components (or None = all of them) that are dynamics, not geometry: nothing visible fixes them.
#   seat        [theta/theta_rest, sin, cos, omega/2]                       -> omega
#   toilet_geom [front_x, underside_z, thickness, half_width, open_front, gap_half_width, mass, theta_rest,
#                theta_balance, lip_overhang, bumper_h, hinge friction, hinge damping, soft_close] -> mass, friction,
#                damping, soft_close
#   sd          [side, slammed, worst_impact]                               -> slammed, worst_impact
HIDDEN_COMPONENTS: dict[str, tuple[int, ...] | None] = {
    "qvel": None,
    "seat": (3,),
    "blade_force": None,
    "seat_torque": None,
    "toilet_geom": (6, 11, 12, 13),
    "lag": None,
    "sd": (1, 2),
}


def hidden_indices() -> list[int]:
    """Indices of the state the teacher's actor must not use (30 of 96)."""
    out: list[int] = []
    for name, components in HIDDEN_COMPONENTS.items():
        span = SLICES[name]
        parts = range(span.stop - span.start) if components is None else components
        out.extend(span.start + k for k in parts)
    return sorted(out)


def visible_mask(device=None) -> torch.Tensor:
    mask = torch.ones(STATE_DIM, dtype=torch.bool, device=device)
    mask[hidden_indices()] = False
    return mask


def layout(env) -> list[tuple[str, int]]:
    """(field, size) runs of the env's flat state, read from the env itself."""
    from toilet_seat_rl.legacy.distill_vision import check_layout

    runs: list[list] = []
    for full in check_layout(env):
        name = full.split(".", 1)[1]
        if runs and runs[-1][0] == name:
            runs[-1][1] += 1
        else:
            runs.append([name, 1])
    return [(name, size) for name, size in runs]


def check(env) -> None:
    """Raise if the env's state is not the layout this module (and the hidden-input mask) assumes."""
    found = layout(env)
    wanted = list(FIELDS)
    if found != wanted:
        raise ValueError(f"state layout differs from distill.schema.FIELDS:\n found {found}\n wanted {wanted}")
