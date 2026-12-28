"""Real-arm streaming emulation for the jinx2 xArm7 (bcr_robot JointStreamingRequesterState + xArm servo), used as the
'pd_joint_delta_pos' arm controller when ToiletSeatUpEnv(arm_stream={...}) is set. The control-mode NAME stays
pd_joint_delta_pos, so checkpoints keep the control mode the robot loader requires (bcr_dnn_py su_rl/checkpoint.py).

Robot (fitted on 33 streamed runs, 10,221 steps; scratchpad retrain/arm-sysid): the policy sees q_k; the ML server sends
T_k = q_k + k * s * 0.05 * clip(a); ~20 ms later the robot samples the arm state and starts a ramp to T_k over 1/15 s,
then holds T_k (TrajectoryReplace: the next goal starts from the then-current arm state); the arm follows with a pure
delay and a first-order lag. Net: 0.30 of each command per step, mostly on the next step.
Sim, per 120 Hz substep: goal start after goal_delay_sub substeps (ramp from the fetched qpos), ramp over ramp_sub,
fractional pure delay act_delay_sub, first-order lag lag_T1, result = PD drive target (PD 1e4 / 300 unchanged).
Nominal (2, 1.0, 0.045) replays the robot's recorded absolute targets to 0.31-0.43 mrad RMSE.
goal_delay 0, act_delay 0, lag_T1 0 is the training controller (linear interpolation over the step): 'nolag'.

Per-env parameters are resampled per episode in reset_envs(), which the env calls from _initialize_episode. ManiSkill
3.0.1 calls controller.reset() after every (also partial) reset with the reset mask set back to all ones, so reset()
only initialises on its first call. get_state() is {} so the agent proprioception (obs[0:23]) is unchanged.
"""
from dataclasses import dataclass

import numpy as np
import torch

from mani_skill.agents.controllers.pd_joint_pos import PDJointPosController, PDJointPosControllerConfig


class StreamJointPosController(PDJointPosController):
    config: "StreamJointPosControllerConfig"
    sets_target_qpos = True
    sets_target_qvel = False

    def _init_buffers(self):
        n, dof, dev = self.scene.num_envs, len(self.joints), self.device
        c = self.config
        self._dmax = int(np.ceil(c.act_delay_max_sub)) + 2
        self._buf = torch.zeros(n, self._dmax, dof, device=dev)
        self._ptr = 0
        self._x = torch.zeros(n, dof, device=dev)          # PD drive target (after delay + lag)
        self._rs = torch.zeros(n, dof, device=dev)         # ramp start (arm state at goal start)
        self._rt = torch.zeros(n, dof, device=dev)         # ramp target = the last target T_k-1
        self._rp = torch.full((n,), 1e6, device=dev)       # substeps since the ramp started
        self._pend = torch.zeros(n, dof, device=dev)       # target waiting for its goal delay
        self._has_pend = torch.zeros(n, dtype=torch.bool, device=dev)
        self._sub = 0
        self.step_gap = torch.zeros(n, device=dev)         # max_j |T_k - q(goal start)|: the robot's 0.051 rad step check
        # the robot's step guard (bcr_robot JointStreamingStepGuard) sees T = q_k + k * delta with k <= 1 against the arm
        # state when the goal starts: guard_t = q_k + min(gain, 1) * delta, guard_q = q(goal start); the env checks them
        self._guard_t = torch.zeros(n, dof, device=dev)
        self.guard_t = torch.zeros(n, dof, device=dev)
        self.guard_q = torch.zeros(n, dof, device=dev)
        self.nolag = torch.zeros(n, dtype=torch.bool, device=dev)
        self.goal_delay_sub = torch.full((n,), int(c.goal_delay_sub), device=dev, dtype=torch.long)
        self.act_delay_sub = torch.full((n,), float(c.act_delay_sub), device=dev)
        self.lag_T1 = torch.full((n,), float(c.lag_T1), device=dev)
        self.gain = torch.full((n,), float(c.gain), device=dev)

    def reset(self):
        super().reset()
        if not hasattr(self, "_buf") or self._buf.shape[0] != self.scene.num_envs:
            self._init_buffers()
            self.reset_envs(torch.arange(self.scene.num_envs, device=self.device), self.qpos)
        self.set_drive_targets(self._x)

    def reset_envs(self, env_idx, qpos):
        """Emulation state of env_idx at rest at qpos (n_idx, dof); parameters resampled when randomize."""
        if not hasattr(self, "_buf") or self._buf.shape[0] != self.scene.num_envs:
            self._init_buffers()
        env_idx = torch.as_tensor(env_idx, device=self.device).long()
        q = torch.as_tensor(qpos, device=self.device, dtype=torch.float32)[:, :self._x.shape[1]]
        self._buf[env_idx] = q[:, None, :]
        for t in (self._x, self._rs, self._rt, self._pend, self._guard_t, self.guard_t, self.guard_q):
            t[env_idx] = q
        self._rp[env_idx] = 1e6
        self._has_pend[env_idx] = False
        self.step_gap[env_idx] = 0.0
        c, k, dev = self.config, len(env_idx), self.device
        if c.randomize:
            u = lambda lo, hi: lo + (hi - lo) * torch.rand(k, device=dev)
            self.goal_delay_sub[env_idx] = torch.randint(int(c.goal_delay_range[0]), int(c.goal_delay_range[1]) + 1, (k,), device=dev)
            self.act_delay_sub[env_idx] = u(*c.act_delay_range)
            self.lag_T1[env_idx] = u(*c.lag_T1_range)
            self.gain[env_idx] = u(*c.gain_range)
        else:                                               # an env drawn nolag before gets the nominal values back
            self.goal_delay_sub[env_idx] = int(c.goal_delay_sub)
            self.act_delay_sub[env_idx] = float(c.act_delay_sub)
            self.lag_T1[env_idx] = float(c.lag_T1)
            self.gain[env_idx] = float(c.gain)
        nl = torch.rand(k, device=dev) < c.nolag_p
        self.nolag[env_idx] = nl
        idx = env_idx[nl]
        if len(idx):
            self.goal_delay_sub[idx] = 0
            self.act_delay_sub[idx] = 0.0
            self.lag_T1[idx] = 0.0
            self.gain[idx] = 1.0

    def set_action(self, action):
        action = self._preprocess_action(action)           # clip [-1, 1] -> +-0.05 rad (already tip-speed capped)
        self._step = 0
        self._start_qpos = self.qpos                        # = the observed q
        tgt = action if self.config.absolute else self._start_qpos + self.gain[:, None] * action
        self._target_qpos = tgt
        self._guard_t = self._start_qpos + torch.clamp(self.gain, max=1.0)[:, None] * action
        self._pend = tgt.clone()
        self._has_pend[:] = True
        self._sub = 0

    def before_simulation_step(self):
        c = self.config
        dt = 1.0 / (self._sim_steps * self._control_freq)
        start = self._has_pend & (self.goal_delay_sub == self._sub)
        if bool(start.any()):
            if self.scene.gpu_sim_enabled:
                self.scene.px.gpu_fetch_articulation_qpos()
            q = self.qpos
            # Fixed-shape masking avoids CUDA nonzero synchronizations for every assignment.
            mask = start[:, None]
            self._rs.copy_(torch.where(mask, q, self._rs))
            self._rt.copy_(torch.where(mask, self._pend, self._rt))
            self._rp.masked_fill_(start, 0.0)
            self._has_pend.masked_fill_(start, False)
            self.step_gap.copy_(torch.where(start, (self._pend - q).abs().amax(-1), self.step_gap))
            self.guard_t.copy_(torch.where(mask, self._guard_t, self.guard_t))
            self.guard_q.copy_(torch.where(mask, q, self.guard_q))
        self._rp += 1.0
        a = torch.clamp(self._rp / c.ramp_sub, max=1.0)[:, None]
        r = self._rs + (self._rt - self._rs) * a
        self._ptr = (self._ptr + 1) % self._dmax
        self._buf[:, self._ptr] = r
        dl = torch.clamp(self.act_delay_sub, 0, self._dmax - 2)
        i0 = torch.floor(dl).long()
        fr = (dl - i0.float())[:, None]
        ar = torch.arange(self._buf.shape[0], device=self.device)
        u = self._buf[ar, (self._ptr - i0) % self._dmax] * (1 - fr) + self._buf[ar, (self._ptr - i0 - 1) % self._dmax] * fr
        alpha = torch.where(self.lag_T1 > 0, 1 - torch.exp(-dt / torch.clamp(self.lag_T1, min=1e-6)),
                            torch.ones_like(self.lag_T1))[:, None]
        self._x = self._x + alpha * (u - self._x)
        self.set_drive_targets(self._x)
        self._sub += 1

    def lag_state(self, q, scale=0.05):
        """Privileged teacher obs (14): (T_k-1 - q) and (PD drive target - q), in units of the 0.05 rad action step."""
        q = q[:, :self._x.shape[1]]
        return torch.cat([(self._rt - q) / scale, (self._x - q) / scale], 1)

    def get_state(self):
        return {}


@dataclass
class StreamJointPosControllerConfig(PDJointPosControllerConfig):
    absolute: bool = False
    ramp_sub: float = 8.0
    goal_delay_sub: int = 2
    act_delay_sub: float = 1.0
    act_delay_max_sub: float = 12.0
    lag_T1: float = 0.045
    gain: float = 1.0
    randomize: bool = False
    goal_delay_range: tuple = (2, 3)
    act_delay_range: tuple = (0.5, 1.5)
    lag_T1_range: tuple = (0.035, 0.055)
    gain_range: tuple = (0.85, 1.1)
    nolag_p: float = 0.0
    controller_cls = StreamJointPosController
