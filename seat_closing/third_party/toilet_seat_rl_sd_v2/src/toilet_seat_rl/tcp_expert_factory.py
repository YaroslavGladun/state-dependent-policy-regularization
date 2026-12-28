"""Explicit training-labeler selection; deployment never instantiates an expert."""


def make_expert(env, kind='symmetric', **kwargs):
    from toilet_seat_rl.stall_expert import PushScript
    from toilet_seat_rl.tcp_expert import SymmetricPushScript
    if kind == 'right':
        cls=PushScript
    elif kind in ('symmetric', 'adaptive'):
        cls=SymmetricPushScript
    elif kind in ('candidate', 'adaptive_candidate', 'fast_candidate', 'adaptive_fast_candidate'):
        from toilet_seat_rl.tcp_expert_candidate import CandidatePushScript
        cls=CandidatePushScript
    elif kind in ('hook', 'adaptive_hook'):
        from toilet_seat_rl.tcp_hook_expert import HookPushScript
        cls=HookPushScript
    elif kind in ('axis', 'adaptive_axis'):
        from toilet_seat_rl.tcp_axis_expert import AxisPushScript
        cls=AxisPushScript
    else:
        raise ValueError(f'Unknown expert kind: {kind}')
    if kind in ('fast_candidate', 'adaptive_fast_candidate'):
        from toilet_seat_rl.tcp_approach import balanced_approach_class
        cls=balanced_approach_class(cls)
    if kind in ('adaptive', 'adaptive_candidate', 'adaptive_fast_candidate', 'adaptive_axis', 'adaptive_hook'):
        from toilet_seat_rl.tcp_adaptive_expert import adaptive_script_class
        cls=adaptive_script_class(cls)
    if kind == 'adaptive_hook':
        from toilet_seat_rl.tcp_hook_expert import early_release_class
        cls=early_release_class(cls)
    return cls(env, **kwargs)
