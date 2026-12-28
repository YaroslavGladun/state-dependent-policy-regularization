"""Hook privileged expert: a tooth of the blade's tip crossbar hooks the seat from behind, simulation only.

The blade's tip crossbar ends (stall_env.EARS, +-32 mm across the blade) are the hooks. The blade passes beside the
seat's side edge on the start's side, tip towards the wall; the inner tooth goes HOOK_INSET (8 mm) inside the edge,
behind the top face (the face towards the wall while the seat is up), at stall_env's per-stall hook target (0.30 m up
the seat, x = stall_env._ear_target). Pulling the blade towards the robot then drags the seat closed through the hook:
a free seat past balance (it falls; the adaptive mixin withdraws outward and up), a held seat all the way down.

Orientation: the blade plane (tool x, z) always contains the hinge axis (tool y is normal to it); the free rotation about
the hinge sets the shaft's elevation towards the robot, e(theta), blended e_low..e_high over [elev_low_angle,
elev_high_angle]; the blade direction is additionally turned hook_skew inward within its own plane, so the tool body
behind the tip stays outside the seat edge (stall_hook_poses: HOOK_SKEW). Tool x is the hinge axis projected off the
blade direction, close to the start pose's own x (no wrist half-turn). The way in (approach, then pre) is beside the
edge: the inner tooth HOOK_AROUND outside the edge HOOK_FRONT in front of the top face, then outside at hook depth,
then in. Same phase machine, IK and retreat as CandidatePushScript. Hinge pose, seat keypoints and the brake-free
fall detector inputs are privileged: a training labeler, never part of a deployment actor.
"""
import math

import torch

from toilet_seat_rl.stall_env import EARS, HOOK_AROUND, HOOK_BEHIND, HOOK_FRONT
from toilet_seat_rl.stall_expert import DEG, P, pose
from mani_skill.utils.geometry.rotation_conversions import quaternion_to_matrix as base_q2m
from toilet_seat_rl.tcp_axis_expert import smooth_blend
from toilet_seat_rl.tcp_expert_candidate import CandidatePushScript


def rotate_about(axis, angle):
    """(N,3,3) rotations by angle (N,) about unit axes (N,3) (Rodrigues)."""
    k = axis/axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    K = torch.zeros(len(k), 3, 3, device=k.device, dtype=k.dtype)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    s, c = angle.sin()[:, None, None], angle.cos()[:, None, None]
    return torch.eye(3, device=k.device, dtype=k.dtype)+s*K+(1-c)*(K @ K)


class HookContactMixin:
    def __init__(self, env, *, hook_elev_high_deg=20., hook_elev_low_deg=45., hook_elev_high_angle_deg=80.,
                 hook_elev_low_angle_deg=30., hook_skew_deg=25., hook_depth=.004, hook_around=HOOK_AROUND,
                 hook_front=HOOK_FRONT, hook_keep=.1, hook_free_deg=60., hook_x=None, hook_normal=False,
                 hook_push_radius=None, hook_wrist_clear_weight=0., hook_wrist_clear_margin=.05, hook_wrist_turn_deg=40.,
                 hook_wrist_skew_deg=0., hook_wrist_last_phase='pre', **kwargs):
        # hook_wrist_clear_weight > 0: in approach/pre/engage/push the target is also turned about the hinge axis through
        # the inner tooth (the blade plane keeps the hinge axis) by the angle in [-hook_wrist_turn, +hook_wrist_turn]
        # minimising weight * min(3, (margin - gap) / margin)^2 + (angle / turn)^2, gap = the smallest world-AABB gap from
        # the parts rigid with the tool (link7, gripper, phalanges, fingers, camera, tool body) to the stall panels
        # (accessories included). The wrist's pose follows from the target alone, so no IK per candidate.
        # hook_wrist_skew_deg > 0 adds a second turn, about the blade-plane normal through the tooth (the plane keeps the
        # hinge axis), in [-skew, +skew]: the turn about the hinge cannot move the wrist towards or away from a side wall.
        # hook_wrist_last_phase: the last phase it acts in ('pre'; with 'push' the turned tool body pressed the seat over
        # 20 N in engage, probe hook_wr4_a rows 8, 43, 46).
        # tcp_hook_dagger_v10 and its expert hit the toilet-paper cases with arm_camera_body in approach/pre; a null-space
        # (elbow) clearance cost on the camera moved it by millimetres only (probes hook_fx_w4_a / w16_a: 55/64 vs 54/64).
        self.wrist_weight, self.wrist_margin = float(hook_wrist_clear_weight), float(hook_wrist_clear_margin)
        self.wrist_turn, self.wrist_skew = float(hook_wrist_turn_deg)*DEG, float(hook_wrist_skew_deg)*DEG
        self.wrist_last = P[hook_wrist_last_phase]
        if not 0 <= self.wrist_skew <= 45*DEG or self.wrist_last > P['push']:
            raise ValueError('hook_wrist_skew in [0, 45] deg and hook_wrist_last_phase up to push required')
        if self.wrist_weight < 0 or self.wrist_margin <= 0 or not 0 < self.wrist_turn <= 90*DEG:
            raise ValueError('hook_wrist_clear_weight >= 0, positive margin and hook_wrist_turn in (0, 90] deg required')
        # hook_push_radius (m): engage -> push once the tip is within this distance of the engage target (the base
        # machine waits for 2 mm or 2 force steps), and push never falls back to engage when the force is lost (a
        # hooked tooth regains it by pulling on). Without it a learner-driven row hovering 2-3 mm off the hook point
        # with no force stays in engage forever: tcp_hook_dagger_v9 timeouts (hook_diag v9_best / v9_r21) sat at the
        # hook point, seat unmoved, expert in engage 400-800 steps, labels ~ a small correction the actor learned as 0.
        self.push_radius = None if hook_push_radius is None else float(hook_push_radius)
        # hook_normal: the blade direction is the top-face normal itself (shaft square to the seat): the tool body,
        # wider (+-42 mm) than the crossbar (+-32 mm), then passes the thin (~1.1 cm) seat edge below its underside.
        self.normal = bool(hook_normal)
        self.hook_x_setting = None if hook_x is None else float(hook_x)
        self.elev = (float(hook_elev_low_deg)*DEG, float(hook_elev_high_deg)*DEG)
        self.elev_angles = (float(hook_elev_low_angle_deg)*DEG, float(hook_elev_high_angle_deg)*DEG)
        self.skew, self.depth = float(hook_skew_deg)*DEG, float(hook_depth)
        self.around, self.front = float(hook_around), float(hook_front)
        self.keep, self.free = float(hook_keep), float(hook_free_deg)*DEG
        if self.elev_angles[1] <= self.elev_angles[0] or not 0 <= self.keep <= 1 or self.free < 0:
            raise ValueError('Ordered elevation angles, hook_keep in [0, 1] and hook_free_deg >= 0 required')
        if not 0 <= self.skew < 60*DEG or not 0 < self.depth < .03 or min(self.around, self.front) <= 0:
            raise ValueError('hook_skew in [0, 60) deg, hook_depth in (0, 3 cm), positive around/front required')
        super().__init__(env, **kwargs)
        u = self.u
        if not hasattr(u, '_ear_target'):
            raise ValueError('The hook expert needs StallSeatClose-v0 hook targets (stall_env._ear_target)')
        self._targets(torch.ones(self.n, dtype=torch.bool, device=self.dev))

    def _ear_rows(self):
        # inner tooth: the crossbar end on the seat side of the blade (tool x points along the hinge, +y_seat)
        ears = torch.tensor(EARS, device=self.dev)
        self.ear_tool = torch.where((self.side > 0)[:, None], ears[1], ears[0])

    def reset(self, mask, a_prev):
        super().reset(mask, a_prev)
        if hasattr(self, 'ear_tool'):
            self._targets(mask)

    def _targets(self, mask):
        """Per-row hook point (seat frame): stall_env._ear_target, or with hook_x the same construction (keypoint edge
        y and top-face z, HOOK_INSET inside the edge) at hook_x, capped 4 cm inside the keypoints' last station."""
        u = self.u
        E = torch.where((self.side > 0)[:, None], u._ear_target[:, 0], u._ear_target[:, 1]).clone()
        if self.hook_x_setting is not None:
            import json
            import numpy as np
            from toilet_seat_rl.stall_env import HOOK_INSET, STALLS
            kp = json.loads((STALLS/'keypoints.json').read_text())
            for row in mask.nonzero().flatten().tolist():
                k = kp[u.env_toilets[row]]['plus' if float(self.side[row]) > 0 else 'minus']
                x = min(self.hook_x_setting, float(k['x'][-1])-.04)
                y, top = (float(np.interp(x, k['x'], k[c])) for c in ('y', 'z_hi'))
                sign = float(self.side[row])
                E[row] = torch.tensor([x, sign*(abs(y)-HOOK_INSET), top+HOOK_BEHIND, sign*abs(y)], device=self.dev)
        if not hasattr(self, 'hook_x'):
            self.hook_x, self.hook_y, self.top, self.edge = (torch.zeros(self.n, device=self.dev) for _ in range(4))
        self.hook_x[mask], self.hook_y[mask] = E[mask, 0], E[mask, 1]
        self.top[mask], self.edge[mask] = E[mask, 2]-HOOK_BEHIND, E[mask, 3].abs()
        self._ear_rows()

    def elevation(self, theta):
        return self.elev[0]+(self.elev[1]-self.elev[0])*smooth_blend(theta, *self.elev_angles)

    def local_frame(self, theta):
        """(N,3,3) tool frame in the seat frame: columns x, y, z (z = blade direction, shaft to tip)."""
        phi = torch.full_like(theta, -math.pi/2) if self.normal else self.elevation(theta)-theta
        zero = torch.zeros_like(theta)
        d = -torch.stack([phi.cos(), zero, phi.sin()], -1)
        inward = torch.stack([zero, -self.side, zero], -1)
        d = math.cos(self.skew)*d+math.sin(self.skew)*inward
        d = d/d.norm(dim=-1, keepdim=True)
        h = torch.stack([zero, torch.ones_like(theta), zero], -1)
        x = h-(h*d).sum(-1, keepdim=True)*d
        x = x/x.norm(dim=-1, keepdim=True)
        return torch.stack([x, torch.linalg.cross(d, x), d], -1)

    def set_phase(self, mask, name, th):
        if self.push_radius is not None and name == 'engage':
            mask = mask & (self.phase != P['push'])
        super().set_phase(mask, name, th)

    def __call__(self, info):
        if self.push_radius is not None:
            near = (self.phase == P['engage']) & (self.last_err[0] < self.push_radius)
            self.set_phase(near, 'push', self.u.seat_art.qpos[:, 0])
        return super().__call__(info)

    def ear_pose(self, theta, ear_local):
        """World tip pose putting the inner tooth at ear_local (N,3, seat frame at theta)."""
        u = self.u
        Rl = self.local_frame(theta); Rs = u._seat_R(theta)
        tcp = ear_local-(Rl @ self.ear_tool[:, :, None])[:, :, 0]
        return pose(Rs @ Rl, (Rs @ tcp[:, :, None])[:, :, 0]+u._hinge)

    def contact(self, theta, offset):
        z = self.top+self.depth-offset[:, 0]
        T = self.ear_pose(theta, torch.stack([self.hook_x, self.hook_y, z], -1))
        return T, self.u._seat_R(theta)[:, :, 2]

    def _waypoint(self, depth):
        theta = self.u.seat_art.qpos[:, 0]
        y = self.side*(self.edge+self.around)
        return self.ear_pose(theta, torch.stack([self.hook_x, y, self.top+depth], -1))

    def pre_pose(self, contact, nw, Rs):
        """Inner tooth HOOK_AROUND outside the edge at hook depth; engage then moves it in, behind the top face."""
        return self._waypoint(self.depth)

    def approach_pose(self, contact, nw, Rs, current):
        """Round the edge: while the inner tooth is in front of the top face and not yet outside the edge, go outside
        the edge HOOK_FRONT in front of the top face; then outside at hook depth."""
        ear = (current[:, :3, :3] @ self.ear_tool[:, :, None])[:, :, 0]+current[:, :3, 3]
        local = (Rs.transpose(1, 2) @ (ear-self.u._hinge)[:, :, None])[:, :, 0]
        front = local[:, 2] < self.top-.003
        inside = self.side*local[:, 1] < self.edge+self.around-.01
        T = self._waypoint(self.depth)
        first = front & inside
        if first.any():
            T[first] = self._waypoint(-self.front)[first]
        return T

    def ik_action(self, Tw, mt, speed_rows):
        """Soft elevation: in approach/pre/engage/push the target turns about the hinge axis, through the inner tooth,
        (1 - hook_keep) of the way towards the current blade direction, at most hook_free (the blade plane keeps the
        hinge axis)."""
        rows = self.phase <= 3
        if self.keep < 1 and rows.any():
            Tw = Tw.clone(); current = self.tip_T()
            h = self.u._seat_R(self.u.seat_art.qpos[:, 0])[:, :, 1]
            R = Tw[:, :3, :3]
            project = lambda v: v-(v*h).sum(-1, keepdim=True)*h
            a, b = project(R[:, :, 2]), project(current[:, :3, 2])
            delta = torch.atan2((torch.linalg.cross(a, b)*h).sum(-1), (a*b).sum(-1))
            delta = ((1-self.keep)*delta).clamp(-self.free, self.free)*rows
            Q = rotate_about(h, delta)
            ear = Tw[:, :3, 3]+(R @ self.ear_tool[:, :, None])[:, :, 0]
            R2 = Q @ R
            Tw[:, :3, :3] = R2; Tw[:, :3, 3] = ear-(R2 @ self.ear_tool[:, :, None])[:, :, 0]
        wrist_rows = self.phase <= self.wrist_last
        if self.wrist_weight and wrist_rows.any():
            Tw = self.wrist_clear(Tw, wrist_rows)
        return super().ik_action(Tw, mt, speed_rows)

    WRIST = ('link7', 'gripper', 'left_control_phalange', 'right_control_phalange', 'left_support_phalange',
             'right_support_phalange', 'left_finger', 'right_finger', 'arm_camera_body', 'tool_body')

    def _wrist_setup(self):
        """Corners of the parts rigid with blade_tip, in the blade_tip frame (fixed joints from link7 on, measured once
        from the live poses), and each row's stall panels (FixtureClearance's set: panel__*, no entrance door)."""
        u = self.u; tip = self.tip_T()[0]; inv_tip = torch.linalg.inv(tip); pts = []
        for name in self.WRIST:
            link = u.agent.robot.links_map[name]
            corners = torch.cat([c for m, c in u._start_geometry.parts if m == name])
            Tl = pose(base_q2m(link.pose.q[:1]), link.pose.p[:1])[0]
            pts.append((inv_tip[:3, :3] @ (Tl[:3, :3] @ corners.T+Tl[:3, 3:])+inv_tip[:3, 3:]).T)
        self.wrist_pts = pts
        panels = [[n['bounds'] for n in m['nodes'] if n['name'].startswith('panel__') and n['name'] != 'panel__entrance_door']
                  for m in u.toilet_meta]
        width = max(1, max(map(len, panels)))
        self.wrist_panels = torch.full((self.n, width, 2, 3), 100., device=self.dev); self.wrist_panels[:, :, 1] += 1
        for row, values in enumerate(panels):
            if values:
                self.wrist_panels[row, :len(values)] = torch.tensor(values, device=self.dev)

    def wrist_gap(self, R, p):
        """Smallest world-AABB gap (N, C) from the wrist parts to the panels for tip poses R (N,C,3,3), p (N,C,3)."""
        lo_p, hi_p = self.wrist_panels[:, None, None, :, 0], self.wrist_panels[:, None, None, :, 1]
        lows, highs = [], []
        for c in self.wrist_pts:
            w = torch.einsum('ncij,kj->ncki', R, c)+p[:, :, None]
            lows.append(w.amin(2)); highs.append(w.amax(2))
        lo, hi = torch.stack(lows, 2)[:, :, :, None], torch.stack(highs, 2)[:, :, :, None]   # (N,C,L,1,3)
        gap = torch.maximum(lo_p-hi, lo-hi_p).amax(-1)                                        # (N,C,L,B)
        return gap.amin((-1, -2))

    def wrist_clear(self, Tw, rows):
        if not hasattr(self, 'wrist_pts'):
            self._wrist_setup()
        h = self.u._seat_R(self.u.seat_art.qpos[:, 0])[:, :, 1]
        R = Tw[:, :3, :3]; ear = Tw[:, :3, 3]+(R @ self.ear_tool[:, :, None])[:, :, 0]
        a = torch.linspace(-1, 1, 33 if not self.wrist_skew else 17, device=self.dev)
        b = torch.linspace(-1, 1, 9, device=self.dev) if self.wrist_skew else torch.zeros(1, device=self.dev)
        a, b = (v.flatten() for v in torch.meshgrid(a, b, indexing='ij'))
        n, C = len(R), len(a)
        Q = rotate_about(h.repeat_interleave(C, 0), (a*self.wrist_turn).repeat(n)).view(n, C, 3, 3)
        Rc = Q @ R[:, None]
        if self.wrist_skew:     # then about the turned blade-plane normal (tool y), still through the tooth
            S = rotate_about(Rc[:, :, :, 1].reshape(-1, 3), (b*self.wrist_skew).repeat(n)).view(n, C, 3, 3)
            Rc = S @ Rc
        pc = ear[:, None]-(Rc @ self.ear_tool[:, None, :, None])[..., 0]
        gap = self.wrist_gap(Rc, pc)
        cost = self.wrist_weight*((self.wrist_margin-gap)/self.wrist_margin).clamp(0, 3).square()+a.square()+b.square()
        k = cost.argmin(-1); ar = torch.arange(n, device=self.dev)
        Tw = Tw.clone()
        Tw[rows, :3, :3] = Rc[ar, k][rows]; Tw[rows, :3, 3] = pc[ar, k][rows]
        self.wrist_gap_now = gap[:, ((a == 0) & (b == 0)).nonzero()[0, 0]]
        return Tw


class HookPushScript(HookContactMixin, CandidatePushScript):
    """Tooth hook on the candidate expert's IK, clearance and phase machinery."""


class EarlyReleaseMixin:
    """Unhook every seat once, hook_release_deg past its balance point, whatever its hinge: the adaptive escape (tooth
    outward and up) starts while a free seat still turns slowly, so the tool body is out of the seat's swing before it
    falls. A held seat stays put; the adaptive recovery (stationary seat) restarts the approach, re-hooks it and pulls it
    the rest of the way (no second release). Balance comes from the seat model, a privileged expert input.
    hook_release_free_only: release early only seats without the hinge brake (privileged held flag); a held seat is
    pulled closed in one go, so the teacher never sees escape and pull labels on the same held-seat states."""
    def __init__(self, env, *, hook_release_deg=2., hook_release_free_only=False, **kwargs):
        self.release = float(hook_release_deg)*DEG; self.free_only = bool(hook_release_free_only)
        super().__init__(env, **kwargs)
        self.released = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        update = self.fall.update

        def wrapped(theta, omega, force, pushing, step):
            new, recover = update(theta, omega, force, pushing, step)
            early = pushing & ~self.fall.active & ~self.released & (theta < self.fall.balance-self.release)
            if self.free_only:
                early = early & ~self.u._held
            if early.any():
                self.fall.active |= early; self.fall.trigger_count += early.long()
                self.fall.age[early] = 0; self.fall.still[early] = 0
                new = new | early
            self.released |= new
            return new, recover
        self.fall.update = wrapped

    def reset(self, mask, a_prev):
        super().reset(mask, a_prev)
        if hasattr(self, 'released') and self.t == 0:
            self.released[mask] = False


def early_release_class(adaptive_class):
    return type('EarlyRelease'+adaptive_class.__name__, (EarlyReleaseMixin, adaptive_class), {})
