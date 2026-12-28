"""Opt-in simultaneous translation/orientation IK for approach and pre-contact.

The historical solver spends joint room on translation before rotation. This
experimental labeler solves the bounded six-dimensional task jointly. It does
not change the controller, source speed cap, collision checks or success rule.
Only physical paired rollouts can establish faster, reliable motion.
"""
import torch

from toilet_seat_rl.tcp_retreat import bounded_directional_action


class BalancedApproachMixin:
    def __init__(self, *args, approach_solver=None, **kwargs):
        self.approach_solver = dict(approach_solver or {})
        allowed = {'rotation_step', 'rotation_weight', 'preference_weight', 'iterations'}
        if set(self.approach_solver)-allowed:
            raise ValueError(f'Unknown approach solver keys: {set(self.approach_solver)-allowed}')
        values = dict(rotation_step=.08, rotation_weight=1., preference_weight=.01, iterations=80)
        values.update(self.approach_solver)
        if min(values['rotation_step'], values['preference_weight'], values['iterations']) <= 0 or values['rotation_weight'] < 0:
            raise ValueError('Invalid approach solver bounds or weights')
        self.approach_solver = values
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def ik_action(self, target, mt, speed_rows):
        original, ep, er = super().ik_action(target, mt, speed_rows)
        selected = speed_rows.nonzero().flatten()
        if not len(selected):
            return original, ep, er
        q = self.u.agent.robot.qpos[:, :7]
        jacobian = self.chain.jacobian(q[selected])
        step = min(float(self.max_tip), float(getattr(self.u, 'tip_speed_cap', .15))/15.)
        rotation_step = float(self.approach_solver['rotation_step'])
        position = ep[selected]
        position = position * (mt[selected, None]/position.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.)
        angular = er[selected]
        angular = angular * (rotation_step/angular.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.)
        # Streaming gain changes actual pending joint targets. The linear TCP
        # constraint remains nominal; conservative gain-aware joint bounds avoid
        # commanding beyond the same expert's soft limits.
        gain = self.u._arm_ctrl().gain[selected].clamp_min(1.)[:, None]
        lower = (self.slo+.005-q[selected])/(.05*gain)
        upper = (self.shi-.005-q[selected])/(.05*gain)
        action, diagnostic = bounded_directional_action(jacobian, position, angular,
            self.a_prev[selected], original[selected], lower_action=lower, upper_action=upper,
            max_action=float(self.max_a), slew=float(self.slew), nominal_tip_step=step,
            rotation_scale=rotation_step, rotation_weight=float(self.approach_solver['rotation_weight']),
            preference_weight=float(self.approach_solver['preference_weight']),
            iterations=int(self.approach_solver['iterations']))
        result = original.clone()
        result[selected] = action
        self.approach_diagnostics = dict(rows=selected, **diagnostic)
        return result, ep, er


def balanced_approach_class(base_class):
    class BalancedApproach(BalancedApproachMixin, base_class):
        pass
    return BalancedApproach
