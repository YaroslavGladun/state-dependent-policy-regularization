"""
ToiletSeatDown-v1: the jinx2 (xArm7 + SprayerBlower) lowers a raised hinged toilet seat onto the rim WITHOUT a slam:
it pulls the seat off its stop past the balance point, holds it (friction on the side face, or the blade under the
front lip) and lowers it to the rim, then backs off. Subclass of ToiletSeatUpEnv (toilet library, stall, contact model,
real-arm streaming lag, step guard): only the start, the seat dynamics, the success rule and the reward differ.

    success  seat on the rim (theta <= 0.5 deg), no slam in the episode, at rest, blade off the seat and
             >= success_retreat away, for HOLD_STEPS control steps
    slam     the seat reaches the rim faster than sd_omega_success (closing speed on the last 10 deg, extrapolated to
             the rim when the blade does not hold it), or lands on the blade that fast below the balance point (a falling
             seat caught by an arm parked in its sweep); every closing / landing is measured. Not a failure, but that
             episode cannot succeed and its reward stays at the slam level. The user first asked for <= 0.8 rad/s
             (sd_omega_gentle, still the reward's best grade), then accepted a softened goal (2026-10-28): success at
             <= 2.5 rad/s (free fall 6.8-8), the reward grading lower impacts higher. sd_allow_slam=True (user,
             2026-10-28: "slams are fine for now, it must train faster"): no slam concept at all, the impact is only
             reported; the task is then the scripted SeatDown's: pull past balance, let go, keep clear.
    fail     any robot contact other than blade <-> seat, or a step the robot's streaming guard would reject

Start: the SeatDown observe arm poses of the VMP2 plans (notes/seat_down.md) + qpos noise; the seat side the policy
works on is the start's side (right family -> toilet +y = robot right). The seat starts on its stop (theta_rest), or
closed (the plans' SD_skip: done without touching it), or pre-opened just above balance.

Local canonical convention: seat_angle = theta = 0 when closed; seat_omega = dtheta/dt.
closing_progress = theta_rest - theta is separate and is used by legacy training logs.
The imported source policy is migrated explicitly by toilet_seat_rl.migrate_teacher.
The prior robot done-rule based on progress does not apply to this new canonical auxiliary head.
tau_open remains the closing torque shaping feature; tau_open_raw is opening torque.
Targets for shaping: hook_l = the grab point G on the outer side face (scripts/sd/sd_keypoints.json), hook_r = the
seat-up hook under the front lip C on the start's side; hook / d_hook = G before balance, C after.

Physics (friction study 2026-10-27, notes/seat_down.md): PGS solver (PhysX TGS, ManiSkill's default, holds a sideways
pressed seat with ~0.5x the material friction), and per env the blade and the seat share one material with static
friction U(sd_mu) (sd_wet_p of the envs U(sd_mu_wet): wet seats), kinetic = U(sd_mu_kin) x static; fixed per env at load.
PGS also doubles the hinge's joint friction against TGS (on which the library's joint_friction was set): it is scaled
by sd_hinge_friction_scale (0.5 with PGS) so the seats keep their TGS behaviour past balance. The blade's support of the
seat (tau_open_raw) comes from the seat's dynamics (I theta'' + mean over the substeps of D theta' + gravity), since the
contact query reports normal forces only and a friction hold would get no credit; it is capped by what the contact can
supply (normal-force torque + mu x normal force x lever), so hinge stiction is not credited to a grazing blade; at the
joint limits it is the normal-force torque. The episode's slam state (slammed, worst impact) is in the obs ('sd').

Curriculum (train_ppo --penalty-ramp sets penalty_scale k): extra seat damping U(0, sd_cx_max * (1 - k)) N m s / rad
below the balance point WHILE THE BLADE TOUCHES THE SEAT: it helps the hold (the lagged blade moves ~4.5 cm/s, ~0.16
rad/s at 0.28 m), but a released seat falls freely, so "pull and let go" never closes gently. Not in the obs. Eval
(k = 1): none. The extra damping scales with the contact force (full from 10 N), so a graze does not brake the seat.
The defaults (SD_DEFAULTS, STALL_SD, ARM_STREAM_SD, START_STATES_SD) are part of ToiletSeatDown-v1: register a new id
rather than change them under existing checkpoints. Scripts that drop the 'stall' key to get a no-stall env must pass
stall=False here (the default is the stall).
"""
import json
import math
from pathlib import Path

import numpy as np
import sapien
import torch

from mani_skill.utils.registration import register_env

import toilet_seat_env as TSE
from toilet_seat_env import DEG, ToiletSeatUpEnv

# VMP2 SeatDown observe states, deg (95 tasks of SU_SD_Restroom{1,2,3}.plan, scripts/sd/vmp2/start_states_sd.json):
# bcr_core Right_Observe_State and its inward / other-elbow variants (80 tasks), Left_Observe_State (14) and the medoid
# of the other left configurations
START_STATES_SD = {
    'sd_right': [-104.7, -37.7, -313.3, 60.2, 81.3, 67.9, 10.8],
    'sd_right_in': [-90.8, -56.3, -322.5, 51.5, 85.3, 70.5, 21.6],
    'sd_right_alt': [-63.2, -23.1, -338.1, 58.5, 61.7, 46.1, 17.8],
    'sd_left': [-93.2, 38.1, -215.0, 53.9, -75.5, 61.9, 164.2],
    'sd_left_b': [-129.0, 29.6, -194.3, 47.9, -62.5, 40.7, 160.8],
}
TSE.START_STATES.update(START_STATES_SD)      # the base class reads this dict at reset and for the stall start envelope

KEYPOINTS = Path(__file__).resolve().parents[3] / 'assets/scene/keypoints.json'
# robot root ahead of the HINGE (VMP2 SD 1.165-1.317), lateral as wide as the mt11 seat-up placement (the operator's)
STALL_SD = dict(base_dist=(1.14, 1.33), base_lateral=(-0.15, 0.17), corner_dist=(1.04, 1.18), front_from_base=(-0.06, 0.20))
# the robot's Run DNN streaming (arm_stream.py, fitted on the 2026-10-26 robot runs), per-env randomised
ARM_STREAM_SD = dict(randomize=True, goal_delay_range=[2, 3], act_delay_range=[0.5, 1.5], lag_T1_range=[0.035, 0.055],
                     gain_range=[0.85, 1.1], nolag_p=0.1)
# bcr_robot has no SeatDown tip workspace (StreamedTipWorkspaceInRobotBase: nullopt): joint step and tip speed only
STEP_GUARD_SD = dict(box_min=(-9.0, -9.0, -9.0), box_max=(9.0, 9.0, 9.0))
SD_DEFAULTS = dict(
    start_states=('sd_right', 'sd_right', 'sd_right_in', 'sd_right_alt', 'sd_left'),    # right 80 %, left 20 % (VMP2)
    qpos_noise=0.1, toilet_obs=True, stall=True, stall_obs=True, hook_side='by_start', hook_min_gap=0.015,
    qvel_obs='diff', arm_stream=ARM_STREAM_SD, lag_obs=True, step_guard=STEP_GUARD_SD,
    tip_speed_cap=0.15, tip_speed_limit=0.2, tip_speed_weight=5.0, force_limit=40.0, force_weight=1.0,
    success_retreat=0.05, stop_push_weight=2.0, omega_limit=0.4, omega_weight=2.0,
    self_clear_weight=0.5, self_clear_margin=0.02, stall_clear_weight=1.0, stall_clear_margin=0.06,
)
CLOSED = 2.0 * DEG              # seat on the rim
WINDOW = 10.0 * DEG             # the closing impact is the max |omega| below this angle
REARM = 2.5 * DEG              # a closed seat lifted above this can close (and be measured) again (bounce < 0.4)
GRAVITY = 9.81


@register_env('ToiletSeatDown-v1', max_episode_steps=600)
class ToiletSeatDownEnv(ToiletSeatUpEnv):
    """40 s limit: under the real arm's lag the blade moves ~4-5 cm/s (lowering along a ~0.45 m arc takes ~10 s)."""
    NO_NORM_KEYS = ToiletSeatUpEnv.NO_NORM_KEYS + ('sd',)

    def __init__(self, *args, sd_omega_gentle=0.8, sd_omega_success=2.5, sd_omega_zero=6.0, sd_cx_max=10.0,
                 sd_closed_p=0.1, sd_preopen_p=0.15, sd_x_grab=0.28, sd_mu=(0.15, 0.5), sd_mu_wet=(0.10, 0.25),
                 sd_wet_p=0.25, sd_mu_kin=(0.75, 0.9), sd_mu_seed=0, sd_pgs=True, sd_hinge_friction_scale=None,
                 sd_allow_slam=False, **kwargs):
        self.sd_allow_slam = sd_allow_slam        # True: any closing counts, no impact grading / penalty
        self.sd_omega_gentle = sd_omega_gentle    # rad/s: the user's first limit (2026-10-27): the reward's best grade
        self.sd_omega_success = sd_omega_success  # rad/s: the softened goal (2026-10-28): success / slam threshold
        self.sd_omega_zero = sd_omega_zero        # rad/s: impacts from here up grade 0 (free fall 6.8-8)
        self.sd_mu, self.sd_mu_wet, self.sd_wet_p, self.sd_mu_kin = sd_mu, sd_mu_wet, sd_wet_p, sd_mu_kin
        self.sd_mu_seed = sd_mu_seed              # the per-env friction draw (fixed per env for the env's lifetime)
        self.sd_pgs = sd_pgs                      # PGS solver (TGS halves the friction of a sideways press)
        self.sd_hinge_friction_scale = (0.5 if sd_pgs else 1.0) if sd_hinge_friction_scale is None \
            else sd_hinge_friction_scale          # keeps the hinges as calibrated under TGS
        self.sd_cx_max = sd_cx_max                # curriculum: max extra damping below balance at penalty_scale 0
        self.sd_closed_p = sd_closed_p            # share of episodes with the seat already down (SD_skip)
        self.sd_preopen_p = sd_preopen_p          # share starting just above balance instead of on the stop
        self.sd_x_grab = sd_x_grab                # m up the seat: the side-face grab point (scripted SD: 0.28)
        kw = {**SD_DEFAULTS, **kwargs}
        st = kw['stall']
        kw['stall'] = {**STALL_SD, **st} if isinstance(st, dict) else (dict(STALL_SD) if st else False)
        # seat-up start names (scripts written for seat-up force start_states=['main']) -> their seat-down side
        su = dict(main='sd_right', right='sd_right', left='sd_left')
        kw['start_states'] = [su.get(n, n) for n in kw['start_states']]
        assert all(n in START_STATES_SD for n in kw['start_states']), kw['start_states']
        sg = kw.get('step_guard')                 # the step guard emulates the streaming path only; no tip box
        kw['step_guard'] = ({**STEP_GUARD_SD, **sg} if isinstance(sg, dict) else dict(STEP_GUARD_SD)) \
            if (sg and kw.get('arm_stream')) else None
        super().__init__(*args, **kw)

    @property
    def _default_sim_config(self):
        cfg = super()._default_sim_config
        cfg.scene_config.enable_tgs = not self.sd_pgs
        return cfg

    def _load_scene(self, options):
        super()._load_scene(options)
        n = self.num_envs
        joint = self.seat_art.active_joints[0]
        for i, m in enumerate(self.toilet_meta):       # before GPU init, like the base class's set_friction
            joint._objs[i].set_friction(self.sd_hinge_friction_scale * float(m['dynamics']['joint_friction']))
        if self.sd_mu is None:                         # legacy contact materials (blade 0.6 / 0.5, seat default)
            self._mu_load = torch.full((n, 2), float('nan'))
            return
        # one material per env, shared by the blade and the seat (PhysX averages a pair, so both carry the pair value)
        gen = torch.Generator().manual_seed(int(self.sd_mu_seed))
        u = lambda: torch.rand(n, generator=gen)
        wet = u() < self.sd_wet_p
        lo = torch.where(wet, self.sd_mu_wet[0], self.sd_mu[0])
        hi = torch.where(wet, self.sd_mu_wet[1], self.sd_mu[1])
        mu_s = lo + (hi - lo) * u()
        mu_d = mu_s * (self.sd_mu_kin[0] + (self.sd_mu_kin[1] - self.sd_mu_kin[0]) * u())
        blade = self.agent.robot.links_map['tool_blade']
        for i in range(n):
            mat = sapien.physx.PhysxMaterial(float(mu_s[i]), float(mu_d[i]), 0.0)
            for obj in (blade._objs[i], self.seat_link._objs[i]):
                for sh in obj.collision_shapes:
                    sh.set_physical_material(mat)
        self._mu_load = torch.stack([mu_s, mu_d], 1)

    # ------------------------------------------------------------------------------------------------------------------
    # per-env constants and buffers
    # ------------------------------------------------------------------------------------------------------------------
    def _after_reconfigure(self, options):
        super()._after_reconfigure(options)
        kp = json.loads(KEYPOINTS.read_text())
        grab, mass, rho, alpha, mgx, inert, d_base, d_sc = [], [], [], [], [], [], [], []
        for m, tid in zip(self.toilet_meta, self.env_toilets):
            s, dyn = m['seat'], m['dynamics']
            xg = min(self.sd_x_grab, float(s['front_x_local']) - 0.12)
            row = []
            for key, sign in (('plus', 1.0), ('minus', -1.0)):
                k = kp[tid][key]
                y, zlo, zhi = (float(np.interp(xg, k['x'], k[c])) for c in ('y', 'z_lo', 'z_hi'))
                row.append([xg, sign * (y + 0.004), zlo + 0.3 * (zhi - zlo)])     # just outside the face, low on it
            grab.append(row)
            mass.append(float(s['mass_kg']))
            c = s['com_local']
            rho.append(math.hypot(float(c[0]), float(c[2])))
            inertia = np.asarray(s['inertia_at_com'], float)
            i_hinge = float(inertia[1, 1]) + float(s['mass_kg']) * (float(c[0]) ** 2 + float(c[2]) ** 2)
            alpha.append(float(s['mass_kg']) * GRAVITY * float(c[0]) / i_hinge)   # free closing accel. at the rim
            mgx.append(float(s['mass_kg']) * GRAVITY * float(c[0]))              # gravity torque at the rim
            inert.append(i_hinge)
            d_base.append(float(dyn['damping'] if self.seat_damping is None else self.seat_damping))
            d_sc.append(float(dyn.get('soft_close_damping', 0.0)))
        t = lambda x: torch.tensor(np.asarray(x, dtype=np.float32), device=self.device)
        self._grab_local = t(grab)                                          # (N, 2, 3): +y side, -y side
        self._seat_mg_rho = t(mass) * GRAVITY * t(rho)                      # max gravity torque about the hinge, N m
        self._alpha_rim, self._mgx_rim = t(alpha), t(mgx)                   # rad/s^2, N m
        self._I_hinge = t(inert)                                            # kg m^2
        self._mu = self._mu_load.to(self.device)                            # (N, 2) blade <-> seat static, kinetic
        self._om_start = torch.zeros(self.num_envs, device=self.device)     # seat omega at the control step start
        z0 = lambda: torch.zeros(self.num_envs, device=self.device)
        self._sup_Dw, self._sup_G, self._tau_sup = z0(), z0(), z0()        # step sums (damping, gravity); last estimate
        self._sup_n = 0
        self._a_prev, self._th_prev = z0(), z0()                           # previous substep: closing speed, angle
        self._d_base, self._d_sc = t(d_base), t(d_sc)
        self._variable_damping = any(value != 0.0 for value in d_sc) or self.sd_cx_max != 0.0
        self._D_cur = self._d_base.clone()                                  # drive damping set on each seat joint
        z = lambda: torch.zeros(self.num_envs, device=self.device)
        zb = lambda: torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._side = torch.ones(self.num_envs, device=self.device)          # +1: toilet +y (robot right)
        self._cx, self._cx_u, self._win = z(), z(), z()
        self._impact, self._catch, self._event_impact = z(), z(), z()      # episode max rim / blade landing; this step
        self._f_sub = z()                                                   # blade <-> seat force, last substep
        self._closed_once, self._closed_event, self._closing, self._touch = zb(), zb(), zb(), zb()

    # ------------------------------------------------------------------------------------------------------------------
    # seat dynamics, every physics substep (the base class calls _apply_soft_close after each one): closing impact and
    # the joint damping = meta damping + soft-close (closing only) + curriculum c_x (below balance, blade touching)
    # ------------------------------------------------------------------------------------------------------------------
    def _contact_forces(self):
        bad, f_seat = super()._contact_forces()
        self._f_sub = f_seat.norm(dim=-1)          # this substep's blade <-> seat force, for _apply_soft_close
        return bad, f_seat

    def _apply_soft_close(self):
        if self.gpu_sim_enabled:
            self.scene.px.gpu_fetch_articulation_qpos()
            self.scene.px.gpu_fetch_articulation_qvel()
        th, om = self.seat_art.qpos[:, 0], self.seat_art.qvel[:, 0]
        a = torch.clamp(-om, min=0.0)               # closing speed
        touch = self._f_sub > self.CONTACT_EPS
        # rim: max closing speed from WINDOW down to the first substep at <= CLOSED, plus the fall still left to the rim
        # (0) when the blade is not holding the seat (the seat is 0.3-0.4 deg up at that substep): free, but not faster
        # than the terminal speed under the joint's current damping (soft-close, curriculum)
        rearm = self._closed_once & (th > REARM)
        self._closed_once &= ~rearm
        self._win = torch.where((th > WINDOW) | rearm, a, torch.maximum(self._win, a))
        hit = (th <= CLOSED) & ~self._closed_once
        # the hit substep is usually already clamped at the limit: extrapolate from the substep before it
        v_free = torch.sqrt(self._a_prev ** 2 + 2.0 * self._alpha_rim * torch.clamp(self._th_prev, min=0.0))
        v_term = self._mgx_rim / torch.clamp(self._D_cur, min=1e-3)
        v_rim = torch.where(touch, self._win,
                            torch.maximum(self._win, torch.minimum(v_free, torch.maximum(self._win, v_term))))
        v_rim = torch.where(hit, v_rim, torch.zeros_like(v_rim))
        self._impact = torch.maximum(self._impact, v_rim)
        self._closed_event |= hit
        self._closed_once |= hit
        # a falling seat landing on the blade below the balance point (an arm parked in its sweep is not a catch)
        land = touch & ~self._touch & (th < self._theta_balance - DEG)
        v_land = torch.where(land, torch.maximum(a, self._a_prev), torch.zeros_like(a))   # speed before the contact
        self._catch = torch.maximum(self._catch, v_land)
        self._closed_event |= land & (v_land > 0.5 * self.sd_omega_gentle)
        self._event_impact = torch.maximum(self._event_impact, torch.maximum(v_rim, v_land))
        self._touch = touch
        self._a_prev, self._th_prev = a, th
        # support-torque sums over the step, with the damping that acted during this substep
        self._sup_Dw += self._D_cur * om
        self._sup_G += self._seat_mg_rho * torch.sin(self._theta_balance - th)
        self._sup_n += 1
        self._closing = torch.where(om < -0.01, True, torch.where(om > 0.01, False, self._closing))
        if not self._variable_damping:
            return  # Constant per-environment damping is already installed on the joint.
        grip = torch.round(torch.clamp(self._f_sub / 10.0, 0.0, 1.0) * 4) / 4      # contact force, full from 10 N
        D = self._d_base + self._closing * self._d_sc + self._cx * (th < self._theta_balance) * grip
        ch = torch.nonzero((D - self._D_cur).abs() > 1e-6).flatten()
        if len(ch):
            joint = self.seat_art.active_joints[0]
            for i, d in zip(ch.tolist(), D[ch].tolist()):
                joint._objs[i].set_drive_properties(0.0, d)
            self._D_cur[ch] = D[ch]

    def _before_control_step(self):
        super()._before_control_step()
        self._closed_event.zero_()
        self._event_impact.zero_()
        self._om_start = self.seat_art.qvel[:, 0].clone()
        self._sup_Dw.zero_()
        self._sup_G.zero_()
        self._sup_n = 0
        self._cx = self._cx_u * self.sd_cx_max * (1.0 - self.penalty_scale)   # follows the curriculum within episodes

    # ------------------------------------------------------------------------------------------------------------------
    # episode
    # ------------------------------------------------------------------------------------------------------------------
    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        b, dev = len(env_idx), self.device
        with torch.device(dev):
            # the start family gives the side: j2 < 0 for every right observe state, > 0 for every left one
            side = torch.where(self.agent.robot.get_qpos()[env_idx, 1] < 0, 1.0, -1.0)
            self._side[env_idx] = side
            self._hook_ok[env_idx] = torch.where((side > 0)[:, None], self._hook_ok_plus[env_idx],
                                                 self._hook_ok_minus[env_idx])
            self._hook_side_ep[env_idx] = side      # base-class analysis buffers (side_probe, gate_b)
            self._start_left[env_idx] = side < 0
            th_rest, th_bal = self._theta_rest[env_idx], self._theta_balance[env_idx]
            u = torch.rand(b)
            closed = u < self.sd_closed_p
            pre = ~closed & (u < self.sd_closed_p + self.sd_preopen_p)
            lo = th_bal + 0.5 * DEG
            th0 = torch.where(closed, torch.zeros(b), torch.where(pre, lo + torch.rand(b) * (th_rest - lo), th_rest))
            self.seat_art.set_qpos(th0[:, None])
            self.seat_art.set_qvel(torch.zeros(b, 1))
            self._cx_u[env_idx] = torch.rand(b)
            self._cx[env_idx] = self._cx_u[env_idx] * self.sd_cx_max * (1.0 - self.penalty_scale)
            self._win[env_idx] = 0
            self._impact[env_idx] = 0
            self._catch[env_idx] = 0
            self._event_impact[env_idx] = 0
            self._touch[env_idx] = False
            self._a_prev[env_idx] = 0
            self._th_prev[env_idx] = th0
            self._tau_sup[env_idx] = 0
            self._closed_once[env_idx] = th0 <= CLOSED
            self._closed_event[env_idx] = False
            self._closing[env_idx] = False

    # ------------------------------------------------------------------------------------------------------------------
    # geometry, evaluation, observations
    # ------------------------------------------------------------------------------------------------------------------
    def _geometry(self):
        g = super()._geometry()                   # hook / d_hook = the seat-up hook under the lip on the start's side
        gl = torch.where((self._side > 0)[:, None], self._grab_local[:, 0], self._grab_local[:, 1])
        g['grab'] = self._seat_to_world(g['theta'], gl[:, None])[:, 0]
        g['d_grab'] = (self.agent.tip.pose.p - g['grab']).norm(dim=-1)
        return g

    def _support_torque(self, g, touching):
        """Opening torque the blade applies to the seat over the last control step (N m, + = holds it up): from the
        seat's dynamics, I theta'' + D theta' + m g rho sin(theta_bal - theta), so friction counts too; at the joint
        limits (the stop or the rim take the load) from the contact normal force; 0 without blade contact."""
        th, om = g['theta'], g['omega']
        n = max(self._sup_n, 1)
        dyn = self._I_hinge * (om - self._om_start) * self.control_freq + self._sup_Dw / n + self._sup_G / n
        # at most what the contact can supply: the normal force's torque + mu x normal force x lever (hinge stiction
        # holding a seat still is not the blade's doing)
        f_n = (self._seat_fvec / max(self._n_sub, 1)).norm(dim=-1)
        lever = torch.stack([g['face'][:, 0] - self._hinge[:, 0], g['face'][:, 2] - self._hinge[:, 2]], 1).norm(dim=-1)
        mu = torch.nan_to_num(self._mu[:, 0], nan=0.45)
        cap = g['tau_open'].abs() + mu * f_n * lever
        dyn = torch.maximum(torch.minimum(dyn, cap), -cap)
        at_limit = (th >= self._theta_rest - 0.3 * DEG) | (th <= CLOSED)
        return torch.where(touching, torch.where(at_limit, g['tau_open'], dyn), torch.zeros_like(th))

    def evaluate(self):
        g = self._geometry()
        th, om = g['theta'], g['omega']
        forbidden = self._bad_force > self.CONTACT_EPS
        touching_seat = self._seat_force > self.CONTACT_EPS
        if self._in_step:                   # outside a step (autoreset obs) the last in-step estimate stands
            self._tau_sup = self._support_torque(g, touching_seat)
        tau = self._tau_sup
        closed = th <= CLOSED
        worst = torch.maximum(self._impact, self._catch)
        slammed = (worst > self.sd_omega_success) & (not self.sd_allow_slam)
        gentle = ~slammed
        resting = closed & gentle & (om.abs() < 0.1) & ~touching_seat & ~forbidden \
            & (g['d_seat'] >= self.success_retreat * self.penalty_scale)
        guard = self._step_guard(self._in_step)
        if self._in_step:                   # count once per env.step (evaluate also runs inside reset)
            self._streak = torch.where(resting, self._streak + 1, torch.zeros_like(self._streak))
            self._in_step = False
        success = self._streak >= self.HOLD_STEPS
        fail = forbidden if self.terminate_on_contact else torch.zeros_like(forbidden)
        if self.step_guard is not None:
            fail = fail | guard['guard_violation']
        above = th >= self._theta_balance
        return dict(success=success, fail=fail, forbidden_contact=forbidden,
                    seat_angle=th, seat_omega=om, closing_progress=self._theta_rest-th, tipped=closed & gentle,
                    resting=resting, blade_seat_force=self._seat_force.clone(), bad_contact_force=self._bad_force.clone(),
                    d_hook=torch.where(above, g['d_grab'], g['d_hook']), d_seat=g['d_seat'], face=g['face'],
                    hook=torch.where(above[:, None], g['grab'], g['hook']), align=g['align'], tau_open=-tau,
                    tip_speed=g['tip_speed'], seat_omega_substep_max=self._omega_sub.clone(),
                    hook_l=g['grab'], hook_r=g['hook'], theta_rest=self._theta_rest,
                    theta_success=self._theta_rest - CLOSED, platform_clearance=self._platform_clearance(),
                    stall_clearance=self._stall_clearance() if self.stall is not None else torch.full_like(th, 10.0),
                    step_gap=getattr(self._arm_ctrl(), 'step_gap', torch.zeros_like(th)).clone(), **guard,
                    seat_theta=th, seat_omega_raw=om, tau_open_raw=tau, tau_open_pair=g['tau_open'],
                    d_grab=g['d_grab'], d_catch=g['d_hook'], closed=closed, gentle=gentle, slammed=slammed,
                    strict_gentle=worst <= self.sd_omega_gentle, worst_impact_omega=worst,
                    past_balance=th < self._theta_balance - DEG, seat_impact_omega=self._impact.clone(),
                    seat_catch_omega=self._catch.clone(), closed_event=self._closed_event.clone(),
                    event_impact_omega=self._event_impact.clone(), sd_cx=self._cx.clone(), sd_side=self._side.clone(),
                    sd_mu=self._mu[:, 0].clone())

    def _get_obs_extra(self, info):
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:       # appended last (after stall / lag): side, slam state (the reward's)
            obs['sd'] = torch.stack([self._side, info['slammed'].float(),
                                     torch.clamp(info['worst_impact_omega'] / self.sd_omega_zero, 0.0, 2.0)], 1)
        return obs

    # ------------------------------------------------------------------------------------------------------------------
    # reward
    # ------------------------------------------------------------------------------------------------------------------
    def compute_dense_reward(self, obs, action, info):
        """Staged, max 10.
        A (seat above balance, <= 4.5): reach the side-face grab point (<= 1.5) + pull progress to balance (<= 2.5,
          concave) + closing torque of the blade (+-0.5).
        B (between balance and the rim, 5 .. 8): 5 + lowering progress (<= 2.5, concave: a seat parked just past
          balance by the hinge friction earns no more than the slam level) + 0.5 * the blade's support of the seat's
          weight (opening torque / gravity torque, any contact: friction on the side face or under the lip; or half of
          it for staying near either target); with sd_allow_slam + 0.5 * retreat instead (let it fall, keep clear).
        C (closed): 5 + 3 * grade + retreat (<= 1) + still (1), grade = 1 at an impact <= sd_omega_gentle (0.8) falling
          linearly to 0 at sd_omega_zero (6): a gentler closing pays more. Success 10, failure -5.
        After a slam (worst impact > sd_omega_success) every stage is capped at 5 + 3 * grade + 0.5 * retreat.
        So hovering at balance (<= 4.5) < parked past balance ~ hard slam (5 - 5.5) < lowering (5.5 - 8) < closed (8 - 10).
        Penalties: action rate, tip speed > limit, |omega| > omega_limit (any falling), each closing / landing impact
        once, blade force > limit, pushing the seat into its raised stop, platform / stall clearance."""
        th, om = info['seat_theta'], info['seat_omega_raw']
        th_rest, th_bal = self._theta_rest, self._theta_balance
        dg = info['d_grab']
        reach = 0.5 * (1 - torch.tanh(3.0 * dg)) + 0.5 * (1 - torch.tanh(20.0 * dg))
        pull = torch.sqrt(torch.clamp((th_rest - th) / (th_rest - th_bal), 0.0, 1.0))
        r_a = 1.5 * reach + 2.5 * pull + 0.5 * torch.tanh(info['tau_open'] / 0.3)
        lower = torch.clamp((th_bal - th) / th_bal, 0.0, 1.0)
        tau_g = torch.clamp(self._seat_mg_rho * torch.sin(th_bal - th), min=0.05)
        supp = torch.clamp(info['tau_open_raw'] / tau_g, 0.0, 1.0)
        near = 1 - torch.tanh(15.0 * torch.minimum(dg, info['d_catch']))
        retreat = torch.clamp(info['d_seat'] / max(self.success_retreat, 1e-3), 0.0, 1.0)
        if self.sd_allow_slam:      # the seat may fall: once past balance, getting the blade clear pays, holding does not
            r_b = 5.0 + 2.5 * torch.sqrt(lower) + 0.5 * retreat
        else:
            r_b = 5.0 + 2.5 * torch.sqrt(lower) + 0.5 * torch.maximum(supp, 0.5 * near)
        still = ((om.abs() < 0.1) & (info['blade_seat_force'] < self.CONTACT_EPS)).float()
        grade = torch.clamp((self.sd_omega_zero - info['worst_impact_omega'])
                            / (self.sd_omega_zero - self.sd_omega_gentle), 0.0, 1.0)
        if self.sd_allow_slam:
            grade = torch.ones_like(grade)
        r_c = 5.0 + 3.0 * grade + retreat + still * (~info['slammed']).float()
        r = torch.where(th >= th_bal, r_a, r_b)
        r = torch.where(info['closed'], r_c, r)
        r = torch.where(info['slammed'], torch.minimum(r, 5.0 + 3.0 * grade + 0.5 * retreat), r)
        r = torch.where(info['success'], torch.full_like(r, self.REWARD_MAX), r)
        if action is not None and action.shape[-1] == self._prev_action.shape[-1]:
            a = torch.clamp(action, -1, 1)
            r = r - 0.05 * ((a - self._prev_action) ** 2).sum(-1)
            self._prev_action = a.detach().clone()
        ps = self.penalty_scale
        r = r - ps * self.tip_speed_weight * torch.clamp(info['tip_speed'] - self.tip_speed_limit, min=0.0)
        r = r - self.omega_weight * torch.clamp(om.abs() - self.omega_limit, min=0.0)
        g = self.sd_omega_gentle
        if not self.sd_allow_slam:
            r = r - info['closed_event'].float() * torch.clamp((info['event_impact_omega'] - 0.5 * g) / g, 0.0, 4.0)
        if self.self_clear_weight > 0:
            c = info['platform_clearance']
            r = r - self.self_clear_weight * torch.clamp(torch.clamp(self.self_clear_margin - c, min=0.0)
                                                         / self.self_clear_margin, max=2.0) ** 2
        if self.stall is not None and self.stall_clear_weight > 0:
            c = info['stall_clearance']
            r = r - self.stall_clear_weight * torch.clamp(torch.clamp(self.stall_clear_margin - c, min=0.0)
                                                          / self.stall_clear_margin, max=2.0) ** 2
        if self.stop_push_weight > 0:             # pushing the raised seat into its stop (pulling it off is the task)
            into = (th >= th_rest - 1.5 * DEG) & (info['tau_open_raw'] > 0.05)
            r = r - ps * self.stop_push_weight * into.float() * torch.tanh(info['blade_seat_force'] / 40.0)
        r = r - ps * self.force_weight * torch.tanh(torch.clamp(info['blade_seat_force'] - self.force_limit, min=0.0)
                                               / self.force_limit)
        r = torch.where(info['fail'], torch.full_like(r, -5.0), r)
        return r
