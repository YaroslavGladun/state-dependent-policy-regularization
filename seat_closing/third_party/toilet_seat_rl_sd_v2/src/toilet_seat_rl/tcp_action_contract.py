"""Portable TCP action semantics shared by teachers, recurrent students and PPO anchors."""

def action_contract(checkpoint):
    """Reject ambiguity between seven joint commands and seven TCP+null commands."""
    if checkpoint.get('kind') not in ('tcp_state_teacher', 'tcp_recurrent_depth'):
        raise ValueError('Expected a TCP checkpoint with an explicit adapter contract')
    dim = int(checkpoint['action_dim'])
    adapter = dict(checkpoint['metadata']['adapter'])
    expected = 7 if adapter.get('nullspace_action', False) else 6
    if dim != expected:
        raise ValueError(f'Checkpoint action_dim={dim} disagrees with adapter action_dim={expected}')
    # Device and URDF are supplied by the environment/export package, not by a
    # machine-specific checkpoint path.
    if any(k in adapter for k in ('device', 'dtype', 'urdf_path')):
        raise ValueError('Adapter metadata must contain portable control settings only')
    return dim, adapter


def effective_adapter_config(adapter):
    """Freeze constructor defaults actually used by this environment."""
    names = ('joint_delta', 'control_freq', 'translation_step', 'rotation_step', 'tip_speed_cap',
             'max_joint_action', 'damping', 'rotation_weight', 'joint_limit_margin',
             'nullspace_gain', 'joint_limit_epsilon')
    result = {name: getattr(adapter, name) for name in names}
    if adapter.action_dim == 7:
        result.update(nullspace_action=True, nullspace_step=adapter.nullspace_step)
    return result


def canonical_action_contract(checkpoint, environment=None):
    """Compare behavior, rather than explicit-vs-omitted constructor defaults.

For a stored student, prefer the settings recorded from its actual adapter. For
a new training environment, reconstruct exactly TCPActionWrapper.from_env's
static settings and explicit adapter overrides, including the inherited cap.
"""
    from toilet_seat_rl.tcp_control import TCPActionAdapter
    from toilet_seat_rl.tcp_nullspace import TCPNullspaceActionAdapter
    dim, declared = action_contract(checkpoint)
    metadata = checkpoint['metadata']
    env_kw = metadata.get('env_kwargs', {}) if environment is None else environment
    settings = dict(joint_delta=.05, control_freq=15., tip_speed_cap=env_kw.get('tip_speed_cap', .15))
    settings.update(declared)
    if environment is None:
        settings.update(metadata.get('effective_adapter', {}))
    nullspace = settings.pop('nullspace_action', dim == 7)
    if bool(nullspace) != (dim == 7):
        raise ValueError('Effective adapter action dimension disagrees with checkpoint')
    cls = TCPNullspaceActionAdapter if dim == 7 else TCPActionAdapter
    return dim, effective_adapter_config(cls(device='cpu', **settings))

