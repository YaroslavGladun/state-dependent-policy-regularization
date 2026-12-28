"""Opt-in seven-action TCP control: six Cartesian axes plus arm redundancy.

The first six coordinates retain TCPActionAdapter's contract. The last scalar
commands a signed displacement along the geometric Jacobian's 1-D nullspace.
It allows a policy to preserve elbow clearance without observing hidden scene
state. Existing TCP6 policies and the unchanged streaming controller are not
modified. This extension controls first-order redundancy, not collision safety.
"""
import torch

from toilet_seat_rl.tcp_control import TCPActionAdapter


class TCPNullspaceActionAdapter(TCPActionAdapter):
    """Cartesian displacement plus ``action[:, 6] * nullspace_step`` radians.

    The unit null vector uses signed 6x6 Jacobian cofactors in fixed joint order,
    giving a consistent orientation wherever the Jacobian has full row rank.
    Unlike an unsigned SVD vector its sign cannot jump at arbitrary solver
    choices. At a rank-deficient configuration this 1-D chart is undefined; a
    vanishing cofactor vector produces a zero redundancy command. Six-coordinate
    DLS still handles the primary motion. All outputs retain joint, position and
    nominal TCP speed bounds. ``encode_joint_action`` returns matching seven-D
    labels and can run in the GPU collection loop without host synchronization.
    """

    action_dim = 7

    def __init__(self, *args, nullspace_step=.075, **kwargs):
        super().__init__(*args, **kwargs)
        if nullspace_step <= 0:
            raise ValueError("nullspace_step must be positive")
        self.nullspace_step = float(nullspace_step)
        self._cofactor_columns = torch.tensor(
            [[j for j in range(7) if j != i] for i in range(7)],
            device=self.device, dtype=torch.long)
        self._cofactor_sign = torch.tensor([1., -1., 1., -1., 1., -1., 1.],
                                          device=self.device, dtype=self.dtype)

    def nullspace_basis(self, q, jacobian=None):
        """Consistently signed, unit (N,7) basis; zero at degenerate charts."""
        q = self._q(q)
        J = self.chain.jacobian(q) if jacobian is None else jacobian
        minors = J[:, :, self._cofactor_columns].permute(0, 2, 1, 3)
        cofactor = torch.linalg.det(minors)*self._cofactor_sign
        norm = cofactor.norm(dim=-1, keepdim=True)
        return torch.where(norm > 1e-10, cofactor/norm.clamp_min(1e-10), torch.zeros_like(cofactor))

    def _bound_joint_delta(self, q, J, dq):
        low = (self.lower+self.joint_limit_epsilon-q).clamp(max=0)
        high = (self.upper-self.joint_limit_epsilon-q).clamp(min=0)
        dq = torch.maximum(torch.minimum(dq, high), low)
        scale = (dq.abs().amax(-1)/(self.joint_delta*self.max_joint_action)).clamp_min(1.)
        if self.tip_speed_cap is not None:
            speed = (J[:, :3] @ dq.unsqueeze(-1)).squeeze(-1).norm(dim=-1)*self.control_freq
            scale = torch.maximum(scale, speed/self.tip_speed_cap)
        return dq/scale[:, None]/self.joint_delta

    def delta_action(self, q, action, *, frame="base", translation_step=None, rotation_step=None):
        q = self._q(q)
        action = torch.as_tensor(action, device=self.device, dtype=self.dtype)
        if action.ndim == 1:
            action = action[None]
        if action.shape != (len(q), 7):
            raise ValueError("action must have shape (N, 7) matching q")
        action = torch.nan_to_num(action, nan=0., posinf=0., neginf=0.).clamp(-1, 1)
        primary = super().delta_action(q, action[:, :6], frame=frame,
            translation_step=translation_step, rotation_step=rotation_step)
        J = self.chain.jacobian(q)
        dq = primary*self.joint_delta + self.nullspace_basis(q, J)*(action[:, 6:]*self.nullspace_step)
        return self._bound_joint_delta(q, J, dq)

    def encode_joint_action(self, q, source_action):
        q = self._q(q)
        cartesian = super().encode_joint_action(q, source_action)
        primary = super().delta_action(q, cartesian)
        source = self.limit_source_joint_action(q, source_action)
        residual = (source-primary)*self.joint_delta
        scalar = (residual*self.nullspace_basis(q)).sum(-1, keepdim=True)/self.nullspace_step
        return torch.cat([cartesian, scalar.clamp(-1, 1)], -1)
