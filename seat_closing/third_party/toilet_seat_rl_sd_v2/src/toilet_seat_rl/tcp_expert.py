"""Two-sided privileged push expert for simulation-only demonstrations.

Unlike reflecting a tool rotation (which produces an improper frame), this
constructs a new right-handed tool frame on each side of the actual seat mesh.
The robot still solves its actual kinematics. Hidden simulator geometry and
controller gain are expert inputs and must not enter the exported depth actor.
"""
import math

import numpy as np
import torch

from toilet_seat_rl.stall_expert import (
    AIM_ELEV, AIM_HIGH, AIM_LOW, DEG, LEAD, P, PHASE_TIMEOUT, PHI, PRELOAD,
    PushScript, pose, seat_vertices,
)


def sided_support(vertices, x, direction, side, band=.012):
    selected = vertices[(np.abs(vertices[:, 0]-x) < band) & (side*vertices[:, 1] > .03)]
    if not len(selected):
        raise ValueError(f'No seat support vertices at x={x}, side={side}')
    return selected[np.argmax(selected @ np.asarray(direction))]


def tool_frame(normal, shaft_aim):
    """Proper rotation with blade +y outward and blade -z aimed at shoulder."""
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    d = shaft_aim-(shaft_aim*normal).sum(-1, keepdim=True)*normal
    bad = d.norm(dim=-1, keepdim=True) < 1e-8
    axis = torch.nn.functional.one_hot(normal.abs().argmin(-1), 3).to(normal)
    fallback = axis-(axis*normal).sum(-1, keepdim=True)*normal
    d = torch.where(bad, fallback, d)
    d = d/d.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    z, y = -d, normal
    x = torch.linalg.cross(y, z)
    return torch.stack([x, y, z], -1)


class SymmetricPushScript(PushScript):
    """The existing staged push, with per-row geometric side and IK preferences.

This is a candidate expert, not a claim of left-side success. Collector reports
must retain every failed rollout and validate successful trajectory rest starts.
"""
    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        self.side = self.u._side.clone()
        self._build_sided_contacts()
        self._set_preferences()

    def _build_sided_contacts(self):
        tables = []
        for row, meta in enumerate(self.u.toilet_meta):
            side = float(self.side[row])
            # Preserve the original expert's common interpolation grid.
            rest = float(self.th_hi.mean())
            normal = [0., side*math.cos(PHI), math.sin(PHI)]
            xs = [.43 if rest*(1-w) >= 35*DEG else .43+(.34-.43)*(35*DEG-rest*(1-w))/(35*DEG)
                  for w in torch.linspace(0, 1, 13).tolist()]
            vertices = seat_vertices(meta)
            tables.append([sided_support(vertices, x, normal, side) for x in xs])
        self.ctab = torch.as_tensor(np.asarray(tables), dtype=torch.float32, device=self.dev)

    def _set_preferences(self):
        self.plo = self.slo.expand(self.n, 7).clone()
        self.phi = self.shi.expand(self.n, 7).clone()
        self.phi[:, 1] = torch.where(self.side > 0, -.3, self.phi[:, 1])
        self.plo[:, 1] = torch.where(self.side < 0, .3, self.plo[:, 1])
        self.plo[:, 3] = .55

    def reset(self, mask, a_prev):
        super().reset(mask, a_prev)
        changed = (self.side != self.u._side) & mask
        self.side[mask] = self.u._side[mask]
        if changed.any():
            self._build_sided_contacts()
            self._set_preferences()

    def pre_pose(self, contact, nw, Rs):
        """Pre-contact waypoint: the contact pose 2 cm off the face."""
        T = contact.clone(); T[:, :3, 3] += .02*nw
        return T

    def approach_pose(self, contact, nw, Rs, current):
        """Approach waypoint: the contact pose shifted by approach_offset (current tip pose unused here)."""
        T = contact.clone(); T[:, :3, 3] += self.approach_offset(nw, Rs)
        return T

    def approach_offset(self, nw, Rs):
        """Approach waypoint relative to the contact pose: outward, beside the edge, toward the underside."""
        return .02*nw+.02*self.side[:, None]*Rs[:, :, 1]-.04*Rs[:, :, 2]

    def barrier(self, q):
        lo, hi = self.plo, self.phi
        if q.ndim == 3: lo, hi = lo[:, None], hi[:, None]
        return ((self.margin-(q-lo)).clamp(min=0)**2 +
                (self.margin-(hi-q)).clamp(min=0)**2).sum(-1)

    def contact(self, theta, offset):
        u, n = self.u, self.n
        w = ((self.th_hi-theta)/self.th_hi).clamp(0, 1)
        k = w*(self.ctab.shape[1]-1)
        k0 = k.floor().long().clamp(max=self.ctab.shape[1]-2)
        f = (k-k0)[:, None]
        ar = torch.arange(n, device=self.dev)
        C = self.ctab[ar, k0]*(1-f)+self.ctab[ar, k0+1]*f
        phi = torch.full_like(theta, PHI)
        nl = torch.stack([torch.zeros_like(phi), self.side*phi.cos(), phi.sin()], -1)
        Rs = u._seat_R(theta)
        Cw = (Rs @ C[:, :, None])[:, :, 0]+u._hinge
        shoulder = self.shoulder-Cw
        shoulder = shoulder/shoulder.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        h = shoulder.clone(); h[:, 2] = 0
        h = h/h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        v = torch.cat([math.cos(AIM_ELEV)*h[:, :2],
                       torch.full_like(h[:, :1], math.sin(AIM_ELEV))], -1)
        blend = ((AIM_HIGH-theta)/(AIM_HIGH-AIM_LOW)).clamp(0, 1)[:, None]
        aim = ((1-blend)*shoulder+blend*v+
               .3*torch.sin(math.pi*blend)*self.side[:, None]*Rs[:, :, 1])
        aim = aim/aim.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        sl = (Rs.transpose(1, 2) @ aim[:, :, None])[:, :, 0]
        R = Rs @ tool_frame(nl, sl)
        nw = (Rs @ nl[:, :, None])[:, :, 0]
        return pose(R, Cw-offset*nw-(R @ self.cb.expand(n, 3)[:, :, None])[:, :, 0]), nw

    @torch.no_grad()
    def __call__(self, info):
        # Same state machine as PushScript; outward offsets follow the row side.
        u, n, dev = self.u, self.n, self.dev
        th = u.seat_art.qpos[:, 0]; F = info['blade_seat_force']
        is_ = lambda k: self.phase == P[k]
        age = lambda: self.t-self.entry.gather(1, self.phase[:, None])[:, 0]
        self.set_phase(is_('pre') & (age() >= PHASE_TIMEOUT), 'engage', th)
        self.set_phase(is_('engage') & (age() >= PHASE_TIMEOUT), 'push', th)
        e_p, e_r = self.last_err
        self.set_phase(is_('approach') & (e_p < .04) & (e_r < .25) & (self.t > 0), 'pre', th)
        self.set_phase(is_('pre') & (e_p < .015) & (e_r < .12), 'engage', th)
        retreat = is_('retreat')
        if retreat.any():
            T = self.tip_T(); target = T.clone()
            target[:, :3, 3] = T[:, :3, 3]+.02*self.ret_dir
            target[:, :3, :3] = self.T_ret[:, :3, :3]
            self.T_ret[retreat] = target[retreat]
        speed_rows = is_('approach') | is_('pre')
        self.set_phase(is_('retreat') & (info['d_seat'] > .065) & (F < .5), 'hold', th)
        lead = LEAD*(1-e_r/.2).clamp(.25, 1.)
        self.th_hist = torch.roll(self.th_hist, 1, 1); self.th_hist[:, 0] = th
        parked = (th < 2*DEG) & ((self.th_hist.amax(1)-self.th_hist.amin(1)) < .05*DEG) & is_('push')
        if parked.any():
            T = self.tip_T(); T[:, 2, 3] += .10
            self.T_ret[parked] = T[parked]; self.set_phase(parked, 'retreat', th)
        phase = self.phase.clone(); current = self.tip_T(); target = current.clone()
        mt = torch.full((n,), self.max_tip, device=dev)
        preload = torch.full((n, 1), PRELOAD, device=dev)
        contact, nw = self.contact(th, preload); Rs = u._seat_R(th)
        mask = phase == P['approach']
        if mask.any():
            T = self.approach_pose(contact, nw, Rs, current)
            target[mask] = T[mask]
        mask = phase == P['pre']
        if mask.any():
            T = self.pre_pose(contact, nw, Rs); target[mask] = T[mask]
        mask = phase == P['engage']
        if mask.any(): target[mask] = contact[mask]; mt[mask] = self.slow_tip
        mask = phase == P['push']
        if mask.any():
            T, _ = self.contact((th-lead).clamp(min=-3*DEG), preload); target[mask] = T[mask]
        mask = phase == P['retreat']
        if mask.any(): target[mask] = self.T_ret[mask]
        action, ep, er = self.ik_action(target, mt, speed_rows)
        action = torch.where((phase == P['hold'])[:, None], torch.zeros_like(action), action)
        e_p, e_r = ep.norm(dim=-1), er.norm(dim=-1); self.last_err = (e_p, e_r)
        self.touch = torch.where(F > 2., self.touch+1, torch.zeros_like(self.touch))
        self.lost = torch.where(F < .5, self.lost+1, torch.zeros_like(self.lost))
        was = lambda k: phase == P[k]
        self.set_phase(was('approach') & (e_p < .025) & (e_r < .15), 'pre', th)
        self.set_phase(was('pre') & (e_p < .01) & (e_r < .08), 'engage', th)
        self.set_phase(was('engage') & ((self.touch >= 2) | (e_p < .002)), 'push', th)
        back = was('push') & (self.lost >= 10) & (th > self.close)
        self.relost += back.long(); self.set_phase(back, 'engage', th)
        go = was('push') & (th <= self.close)
        if go.any():
            T = current.clone(); T[:, 2, 3] += .10; self.T_ret[go] = T[go]
        self.set_phase(go, 'retreat', th)
        self.set_phase(was('retreat') & (e_p < .01), 'hold', th)
        self.t += 1
        action = torch.maximum(torch.minimum(action, self.a_prev+self.slew), self.a_prev-self.slew)
        self.a_prev = action.clone()
        new_retreat = is_('retreat') & (self.ret_dir.abs().sum(-1) == 0)
        if new_retreat.any():
            local = torch.stack([torch.zeros_like(self.side), .6*self.side, torch.full_like(self.side, .8)], -1)
            direction = (u._seat_R(th) @ local[:, :, None])[:, :, 0]
            self.ret_dir[new_retreat] = direction[new_retreat]
            T = self.tip_T(); T[:, :3, 3] += .07*direction; self.T_ret[new_retreat] = T[new_retreat]
        return action
