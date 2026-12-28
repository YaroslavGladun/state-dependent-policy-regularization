"""A deployable TCP action interface over the existing joint-streaming controller.

The actor commands translation (metres) and rotation (axis-angle radians) relative
to the *current* TCP pose. Batched damped least-squares IK produces the same seven
normalized joint deltas accepted by ``pd_joint_delta_pos``. This module neither
sets joint positions nor replaces the controller's delays, gain or safety checks.
It needs only measured joint positions and the robot URDF; in particular it never
reads the simulated hinge, contact forces, or randomized streaming gain.

All poses/Jacobians use ``base_platform_base_link``. ``frame='tip'`` rotates both
delta vectors by the current TCP rotation; absolute pose targets remain in the
base frame. The caps bound nominal commanded motion (as the existing environment
limiter does), not actual motion under controller lag/contact dynamics.
"""
from pathlib import Path

import pytorch_kinematics as pk
import torch


DEFAULT_URDF = Path(__file__).resolve().parents[2] / "assets/jinx2_arm/jinx2_arm.urdf"


def rotation_vector(matrix):
    """Principal SO(3) logarithm, including finite identity and pi rotations."""
    return pk.transforms.matrix_to_axis_angle(matrix)


def rotation_matrix(vector):
    return pk.transforms.quaternion_to_matrix(pk.transforms.axis_angle_to_quaternion(vector))


def clip_norm(vector, maximum):
    cap = torch.as_tensor(maximum, device=vector.device, dtype=vector.dtype)
    if cap.ndim == 1:
        cap = cap[:, None]
    return vector * (cap / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.)


class TCPActionAdapter:
    """Map six actor outputs to seven existing joint-streaming commands.

    Example integration::

        tcp = TCPActionAdapter.from_env(env)
        joint_action = tcp.delta_action(env.unwrapped.agent.robot.qpos, action6)
        obs, reward, term, trunc, info = env.step(joint_action)

    ``pose_action(q, target_T)`` supports scripted Cartesian teachers. It returns
    the identical joint-command contract; target_T is (N, 4, 4) in robot-base
    coordinates. No integrator or hidden history exists, so partial resets do not
    require adapter resets. Joint-limit avoidance is symmetric between left and
    right starts, unlike the right-side-specific preferences of PushScript.
    """

    action_dim = 6

    def __init__(self, urdf_path=DEFAULT_URDF, *, device="cpu", dtype=torch.float32,
                 joint_delta=.05, control_freq=15., translation_step=.01,
                 rotation_step=.08, tip_speed_cap=.15, max_joint_action=.9,
                 damping=.03, rotation_weight=.4, joint_limit_margin=.15,
                 nullspace_gain=.1, joint_limit_epsilon=.001):
        positive = (joint_delta, control_freq, translation_step, rotation_step,
                    max_joint_action, damping, rotation_weight)
        if any(x <= 0 for x in positive) or max_joint_action > 1:
            raise ValueError("Positive control scales and 0 < max_joint_action <= 1 required")
        if tip_speed_cap is not None and tip_speed_cap <= 0:
            raise ValueError("tip_speed_cap must be positive or None")
        if min(joint_limit_margin, nullspace_gain, joint_limit_epsilon) < 0:
            raise ValueError("Joint-limit margins and nullspace gain must be nonnegative")
        self.device, self.dtype = torch.device(device), dtype
        self.chain = pk.build_serial_chain_from_urdf(
            Path(urdf_path).read_bytes(), "blade_tip", "base_platform_base_link"
        ).to(device=self.device, dtype=dtype)
        if len(self.chain.get_joint_parameter_names()) != 7:
            raise ValueError("TCP adapter expects the seven-joint xArm chain")
        lo, hi = self.chain.get_joint_limits()
        self.lower = torch.tensor(lo, device=self.device, dtype=dtype)
        self.upper = torch.tensor(hi, device=self.device, dtype=dtype)
        self.joint_delta, self.control_freq = float(joint_delta), float(control_freq)
        self.translation_step, self.rotation_step = float(translation_step), float(rotation_step)
        self.tip_speed_cap, self.max_joint_action = tip_speed_cap, float(max_joint_action)
        self.damping, self.rotation_weight = float(damping), float(rotation_weight)
        self.joint_limit_margin, self.nullspace_gain = joint_limit_margin, nullspace_gain
        self.joint_limit_epsilon = joint_limit_epsilon
        self._eye6 = torch.eye(6, device=self.device, dtype=dtype)
        self._eye7 = torch.eye(7, device=self.device, dtype=dtype)
        self._weights = torch.tensor([1., 1., 1., rotation_weight, rotation_weight, rotation_weight],
                                     device=self.device, dtype=dtype)

    @classmethod
    def from_env(cls, env, **kwargs):
        """Bind only static robot/control settings, never randomized hidden state."""
        u = env.unwrapped
        if u.agent.control_mode != "pd_joint_delta_pos":
            raise ValueError("TCP adapter requires the existing pd_joint_delta_pos controller")
        defaults = dict(urdf_path=u.agent.urdf_path, device=u.device,
                        joint_delta=u.agent.delta, control_freq=u.control_freq,
                        tip_speed_cap=u.tip_speed_cap)
        defaults.update(kwargs)
        return cls(**defaults)

    def _q(self, q):
        q = torch.as_tensor(q, device=self.device, dtype=self.dtype)
        if q.ndim == 1:
            q = q[None]
        if q.ndim != 2 or q.shape[-1] != 7:
            raise ValueError("q must have shape (N, 7) or (7,)")
        return q

    def pose(self, q):
        return self.chain.forward_kinematics(self._q(q)).get_matrix()

    def limit_source_joint_action(self, q, action):
        """The env's nominal speed limiter, before label FK; no gain or lag.

        This is for commands recorded before ``env.step``, including the scripted
        teacher's commands. It does not apply this adapter's tighter joint cap.
        """
        q = self._q(q)
        action = torch.as_tensor(action, device=self.device, dtype=self.dtype)
        if action.ndim == 1:
            action = action[None]
        if action.shape != q.shape:
            raise ValueError("source_action must have shape (N, 7) matching q")
        action = torch.nan_to_num(action, nan=0., posinf=0., neginf=0.).clamp(-1, 1)
        if self.tip_speed_cap is not None:
            J = self.chain.jacobian(q)[:, :3]
            speed = (J @ (action*self.joint_delta).unsqueeze(-1)).squeeze(-1).norm(dim=-1)*self.control_freq
            action = action*(self.tip_speed_cap/(speed+1e-9)).clamp(max=1.)[:, None]
        return action

    def encode_joint_action(self, q, source_action):
        """Batched, device-local labels from the source's nominal joint command.

        Input is the seven-action command *before* the existing env limiter.
        The source nominal limiter is applied once before FK. Hidden streaming
        gain and realized lagged motion are deliberately absent from the label.
        """
        q = self._q(q)
        source = self.limit_source_joint_action(q, source_action)
        current = self.pose(q)
        target = self.pose(q + self.joint_delta*source)
        translation = (target[:, :3, 3]-current[:, :3, 3])/self.translation_step
        rotation = rotation_vector(target[:, :3, :3] @ current[:, :3, :3].transpose(-1, -2))/self.rotation_step
        return torch.cat([clip_norm(translation, 1.), clip_norm(rotation, 1.)], -1)

    def _steps(self, translation_step=None, rotation_step=None):
        translation = self.translation_step if translation_step is None else translation_step
        rotation = self.rotation_step if rotation_step is None else rotation_step
        return translation, rotation

    def _solve(self, q, J, translation, rotation):
        # Rotation weighting matches PushScript's metre/radian balancing. A
        # damped projector avoids SVD sign jumps and 41-candidate nullspace scans.
        e = torch.cat([translation, rotation], -1)
        Jw = J * self._weights[None, :, None]
        A = Jw @ Jw.transpose(-1, -2) + self.damping ** 2 * self._eye6
        inverse = torch.linalg.solve(A, self._eye6.expand(len(q), -1, -1))
        pinv = Jw.transpose(-1, -2) @ inverse
        dq = (pinv @ (e * self._weights).unsqueeze(-1)).squeeze(-1)
        if self.nullspace_gain:
            away = ((self.joint_limit_margin - (q-self.lower)).clamp_min(0)
                    - (self.joint_limit_margin - (self.upper-q)).clamp_min(0))
            projector = self._eye7 - pinv @ Jw
            null = self.nullspace_gain * (projector @ away.unsqueeze(-1)).squeeze(-1)
            # An exact zero request holds position, including near a joint limit.
            dq = dq + null * (e.abs().amax(-1, keepdim=True) > 1e-9)
        # Do not ask an already out-of-range joint to move farther out; clipping
        # must not force a sudden jump back inside a limit in one control step.
        low = (self.lower+self.joint_limit_epsilon-q).clamp(max=0)
        high = (self.upper-self.joint_limit_epsilon-q).clamp(min=0)
        dq = torch.maximum(torch.minimum(dq, high), low)
        scale = (dq.abs().amax(-1) / (self.joint_delta*self.max_joint_action)).clamp_min(1.)
        if self.tip_speed_cap is not None:
            speed = (J[:, :3] @ dq.unsqueeze(-1)).squeeze(-1).norm(dim=-1)*self.control_freq
            scale = torch.maximum(scale, speed/self.tip_speed_cap)
        return dq / scale[:, None] / self.joint_delta

    def delta_action(self, q, action, *, frame="base", translation_step=None, rotation_step=None):
        """Normalized (N,6): translation xyz, then a rotation-vector xyz.

        Each vector is capped by its Euclidean norm, so diagonal commands cannot
        exceed the configured per-step displacement/rotation. NaN/Inf inputs are
        replaced by zero; outputs remain bounded before existing env guards.
        """
        q = self._q(q)
        action = torch.as_tensor(action, device=self.device, dtype=self.dtype)
        if action.ndim == 1:
            action = action[None]
        if action.shape != (len(q), 6):
            raise ValueError("action must have shape (N, 6) matching q")
        action = torch.nan_to_num(action, nan=0., posinf=0., neginf=0.).clamp(-1, 1)
        dp, dr = self._steps(translation_step, rotation_step)
        translation = clip_norm(action[:, :3], 1.) * torch.as_tensor(dp, device=q.device, dtype=q.dtype).reshape(-1, 1)
        rotation = clip_norm(action[:, 3:], 1.) * torch.as_tensor(dr, device=q.device, dtype=q.dtype).reshape(-1, 1)
        if frame == "tip":
            R = self.pose(q)[:, :3, :3]
            translation = (R @ translation.unsqueeze(-1)).squeeze(-1)
            rotation = (R @ rotation.unsqueeze(-1)).squeeze(-1)
        elif frame != "base":
            raise ValueError("frame must be 'base' or 'tip'")
        return self._solve(q, self.chain.jacobian(q), translation, rotation)

    def pose_action(self, q, target, *, translation_step=None, rotation_step=None):
        """Track absolute TCP transforms in the robot base frame, with capped error."""
        q = self._q(q)
        target = torch.as_tensor(target, device=self.device, dtype=self.dtype)
        if target.ndim == 2:
            target = target[None]
        if target.shape != (len(q), 4, 4):
            raise ValueError("target must have shape (N, 4, 4) matching q")
        current = self.pose(q)
        dp, dr = self._steps(translation_step, rotation_step)
        translation = clip_norm(target[:, :3, 3]-current[:, :3, 3], dp)
        rotation = clip_norm(rotation_vector(target[:, :3, :3] @ current[:, :3, :3].transpose(-1, -2)), dr)
        return self._solve(q, self.chain.jacobian(q), translation, rotation)
