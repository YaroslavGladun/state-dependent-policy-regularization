"""Hinge-aligned privileged push expert: the blade_tip x axis stays parallel to the seat hinge, simulation only.

Same staged approach/pre/engage/push/retreat machine as CandidatePushScript, but the blade face is laid flat across
the middle of one front arm of the seat instead of against its side edge. In the seat frame (x along the seat from the hinge, y the
hinge axis, z the top-face normal; closing moves the seat towards -z) the outward face normal is n = (sin psi, 0, cos psi)
and the tool frame is x = -y_seat, y = n, z = x cross y = (-cos psi, 0, sin psi); the blade's -y face touches the seat
(as in every existing expert: the sprayer body is offset towards tool +y and must stay off the seat). The start pose
holds the opposite face towards the seat, so the approach first spins the wrist half a turn about the shaft.
The blade x axis is the hinge axis by construction (tcp_env.tool_axis_angle == 0 up to IK tracking error); psi, the
free rotation about x, tilts the face from the top face (psi = 0) over the rim end (psi > 0) and follows a schedule in
theta. The blade sits on the +z side of the seat (towards the wall while raised, on top once closed), pressing along -n.
The hinge pose and seat mesh are privileged: this is a training labeler, never part of a deployment actor.
"""
import math

import numpy as np
import torch

from toilet_seat_rl.stall_expert import DEG, pose, seat_vertices
from toilet_seat_rl.tcp_expert_candidate import CandidatePushScript


def smooth_blend(theta, low, high):
    """0 at theta <= low, 1 at theta >= high, smoothstep between (radians)."""
    b = ((theta-low)/(high-low)).clamp(0, 1)
    return b.square()*(3-2*b)


def arm_support(vertices, x, side, direction, band_x=.012):
    """Support point, in a seat-frame direction, of the side's front-arm vertices near seat-frame x, moved to the arm's
    lateral centre (the face is laid across the whole arm; collision meshes may have no vertex mid-arm)."""
    sel = vertices[(np.abs(vertices[:, 0]-x) < band_x) & (side*vertices[:, 1] > .03)]
    if not len(sel):
        raise ValueError(f'No seat vertices near x={x} on side {side}')
    point = sel[np.argmax(sel @ np.asarray(direction))].copy()
    point[1] = .5*(sel[:, 1].min()+sel[:, 1].max())
    return point


class AxisContactMixin:
    def __init__(self, env, *, axis_psi_high_deg=45., axis_psi_low_deg=25.,
                 axis_psi_high_angle_deg=80., axis_psi_low_angle_deg=30., axis_approach_normal=.03,
                 axis_approach_along=.05, axis_spin_deg=100., axis_psi_free_deg=40., axis_psi_keep=.3,
                 axis_lift_along=.10, axis_lift_out=.06, axis_rim_inset=.05, axis_elev_high_deg=None,
                 axis_elev_low_deg=None, axis_face_z=-.03, axis_edge_z=-.004, **kwargs):
        self.rim_inset = float(axis_rim_inset)
        # Shaft-elevation mode: psi = min(psi_high, theta - e(theta)), e the shaft's elevation above the horizontal
        # towards the robot (e = theta - psi in the plane normal to the hinge), blended e_low..e_high over the
        # psi_low/psi_high angles. The face contact point moves from axis_face_z (psi >= 10 deg, plate over the rim
        # or flat) to the plate's tip edge axis_edge_z (psi <= -5 deg: a plate tilted towards the hinge touches the
        # top face with its tip edge only).
        self.elev = None if axis_elev_high_deg is None else (float(axis_elev_low_deg)*DEG, float(axis_elev_high_deg)*DEG)
        self.face_z, self.edge_z = float(axis_face_z), float(axis_edge_z)
        if not -.0969 <= self.edge_z <= -.0029 or not -.0969 <= self.face_z <= -.0029:
            raise ValueError('Blade contact points must lie on the flat blade face [-.0969, -.0029] m')
        self.spin_deg = float(axis_spin_deg)
        self.psi_free, self.psi_keep = float(axis_psi_free_deg)*DEG, float(axis_psi_keep)
        self.lift_along, self.lift_out = float(axis_lift_along), float(axis_lift_out)
        if not 0 <= self.psi_keep <= 1 or self.psi_free < 0:
            raise ValueError('axis_psi_keep must lie in [0, 1] and axis_psi_free_deg be nonnegative')
        self.psi_high, self.psi_low = float(axis_psi_high_deg)*DEG, float(axis_psi_low_deg)*DEG
        self.psi_high_angle, self.psi_low_angle = float(axis_psi_high_angle_deg)*DEG, float(axis_psi_low_angle_deg)*DEG
        self.axis_approach_normal, self.axis_approach_along = float(axis_approach_normal), float(axis_approach_along)
        if not 0 <= self.psi_low <= 80*DEG or not 0 <= self.psi_high <= 80*DEG:
            raise ValueError('Face tilts psi must lie in [0, 80] deg')
        if self.elev is not None and not (0 <= self.elev[0] <= 90*DEG and 0 <= self.elev[1] <= 90*DEG):
            raise ValueError('Shaft elevations must lie in [0, 90] deg')
        if self.psi_high_angle <= self.psi_low_angle:
            raise ValueError('axis_psi_high_angle_deg must exceed axis_psi_low_angle_deg')
        super().__init__(env, **kwargs)
        self.spin_sign = torch.zeros(self.n, device=self.dev)
        self.spinning = torch.zeros(self.n, dtype=torch.bool, device=self.dev)

    def psi(self, theta):
        b = smooth_blend(theta, self.psi_low_angle, self.psi_high_angle)
        if self.elev is None:
            return self.psi_low+(self.psi_high-self.psi_low)*b
        return (theta-(self.elev[0]+(self.elev[1]-self.elev[0])*b)).clamp(max=self.psi_high)

    def blade_point(self, psi):
        """(N, 3) contact point on the blade, tool frame: the -y face, from face_z (psi >= 10) to edge_z (psi <= -5)."""
        if self.elev is None:
            return self.cb.expand(len(psi), 3)
        b = ((psi/DEG+5)/15).clamp(0, 1)
        point = self.cb.expand(len(psi), 3).clone(); point[:, 2] = self.edge_z+(self.face_z-self.edge_z)*b
        return point

    def _build_sided_contacts(self):
        tables = []
        rest = float(self.th_hi.mean())
        theta = rest*(1-torch.linspace(0, 1, 13))
        blend = ((self.contact_transition-theta)/self.contact_transition).clamp(0, 1)
        psis = self.psi(theta)
        for row, meta in enumerate(self.u.toilet_meta):
            side = float(self.side[row]); vertices = seat_vertices(meta)
            # Seats differ in length: the raised contact sits rim_inset inside this seat's front end.
            high = min(self.contact_x_high, float(meta['seat']['front_x_local'])-self.rim_inset)
            xs = high+(min(self.contact_x_low, high)-high)*blend
            tables.append([arm_support(vertices, float(x), side, [math.sin(p), 0., math.cos(p)])
                           for x, p in zip(xs.tolist(), psis.tolist())])
        self.ctab = torch.as_tensor(np.asarray(tables), dtype=torch.float32, device=self.dev)

    def contact(self, theta, offset):
        u, n = self.u, self.n
        w = ((self.th_hi-theta)/self.th_hi).clamp(0, 1)
        k = w*(self.ctab.shape[1]-1)
        k0 = k.floor().long().clamp(max=self.ctab.shape[1]-2)
        f = (k-k0)[:, None]
        ar = torch.arange(n, device=self.dev)
        C = self.ctab[ar, k0]*(1-f)+self.ctab[ar, k0+1]*f
        psi = self.psi(theta)
        s, c, zero = psi.sin(), psi.cos(), torch.zeros_like(psi)
        normal = torch.stack([s, zero, c], -1)
        x = torch.stack([zero, -torch.ones_like(psi), zero], -1)
        z = torch.stack([-c, zero, s], -1)
        Rs = u._seat_R(theta)
        R = Rs @ torch.stack([x, normal, z], -1)
        Cw = (Rs @ C[:, :, None])[:, :, 0]+u._hinge
        nw = (Rs @ normal[:, :, None])[:, :, 0]
        self.cb_rows = self.blade_point(psi)
        return pose(R, Cw-offset*nw-(R @ self.cb_rows[:, :, None])[:, :, 0]), nw

    def reset(self, mask, a_prev):
        super().reset(mask, a_prev)
        if hasattr(self, 'spin_sign'):
            self.spin_sign[mask] = 0.

    def approach_pose(self, contact, nw, Rs, current):
        """Contact pose shifted by approach_offset. While the wrist is more than spin_deg from the contact orientation
        (the start pose holds the blade face the other way round), the orientation target is the current one turned
        60 deg about the tool's own shaft z, in a direction latched per row: a half-turn has no unique rotation vector."""
        T = super().approach_pose(contact, nw, Rs, current)
        # Lift first: while the tip is on the robot's side of the seat (local z < 0) and not yet above the rim end,
        # go to a point beyond the rim end on that side, then come over the top to the waypoint behind the face.
        local = (Rs.transpose(1, 2) @ (current[:, :3, 3]-self.u._hinge)[:, :, None])[:, :, 0]
        rim = self.ctab[:, 0, 0]
        below = (local[:, 2] < .01) & (local[:, 0] < rim+self.lift_along-.03)
        if below.any():
            lift = torch.stack([rim+self.lift_along, self.ctab[:, 0, 1], torch.full_like(rim, -self.lift_out)], -1)
            T[below, :3, 3] = ((Rs @ lift[:, :, None])[:, :, 0]+self.u._hinge)[below]
        Rc, Rg = current[:, :3, :3], T[:, :3, :3]
        rel = Rc.transpose(1, 2) @ Rg
        angle = torch.acos(((rel.diagonal(dim1=1, dim2=2).sum(-1)-1)/2).clamp(-1, 1))
        spin = angle > self.spin_deg*DEG
        self.spinning = spin.clone()
        new = spin & (self.spin_sign == 0)
        if new.any():
            z = rel[:, 1, 0]-rel[:, 0, 1]   # 2 sin(angle) * axis_z of the relative rotation; sign alone is used
            self.spin_sign[new] = torch.where(z[new] >= 0, 1., -1.)
        if spin.any():
            a = self.spin_sign*math.radians(60.)
            Rz = torch.zeros_like(Rc); Rz[:, 0, 0] = a.cos(); Rz[:, 0, 1] = -a.sin(); Rz[:, 1, 0] = a.sin(); Rz[:, 1, 1] = a.cos(); Rz[:, 2, 2] = 1
            T[spin, :3, :3] = (Rc @ Rz)[spin]
        return T

    def ik_action(self, Tw, mt, speed_rows):
        """Soft psi: in the approach (once the wrist has spun) and contact phases the target's rotation about its own x axis (the hinge) moves (1 - psi_keep)
        of the way towards the current tool's, by at most psi_free, turning about the blade contact point so the
        touching point stays on the seat. The x axis itself is never relaxed."""
        contact_rows = (self.phase <= 3) & ~(self.spinning & (self.phase == 0))
        if self.psi_keep < 1 and contact_rows.any():
            Tw = Tw.clone(); current = self.tip_T()
            R = Tw[:, :3, :3]; x, y, z = R[:, :, 0], R[:, :, 1], R[:, :, 2]
            zc = current[:, :3, 2]
            delta = torch.atan2((zc*(-y)).sum(-1), (zc*z).sum(-1))   # angle about x from target z to current z
            delta = ((1-self.psi_keep)*delta).clamp(-self.psi_free, self.psi_free)*contact_rows
            c, s = delta.cos()[:, None], delta.sin()[:, None]
            y2, z2 = c*y+s*z, -s*y+c*z
            R2 = torch.stack([x, y2, z2], -1)
            cb = getattr(self, 'cb_rows', self.cb.expand(self.n, 3))
            point = Tw[:, :3, 3]+(R @ cb[:, :, None])[:, :, 0]
            Tw[:, :3, :3] = R2; Tw[:, :3, 3] = point-(R2 @ cb[:, :, None])[:, :, 0]
        return super().ik_action(Tw, mt, speed_rows)

    def approach_offset(self, nw, Rs):
        """Off the face and beyond the rim end, so the blade comes over the top of the raised seat."""
        return self.axis_approach_normal*nw+self.axis_approach_along*Rs[:, :, 0]


class AxisPushScript(AxisContactMixin, CandidatePushScript):
    """Hinge-aligned contact on the candidate expert's IK, clearance and phase machinery."""
