"""Isolated candidate full-stroke expert; existing expert defaults stay unchanged.

Contact position and shaft orientation are configurable for offline reachability
search before simulator validation. This privileged expert is training machinery,
never part of a deployment actor.
"""
import math

import numpy as np
import torch

from toilet_seat_rl.stall_expert import DEG, base, pose, seat_vertices
from toilet_seat_rl.tcp_expert import SymmetricPushScript, sided_support, tool_frame


class CandidatePushScript(SymmetricPushScript):
    def __init__(self, env, *, contact_x_high=.43, contact_x_low=.34,
                 contact_transition_deg=35., aim_high_deg=92., aim_low_deg=15.,
                 aim_elev_deg=70., aim_outward=.3, phi_deg=22.,
                 self_clearance_weight=0., self_clearance_margin=.015,
                 fixture_clearance_weight=0., fixture_clearance_margin=.025,
                 fixture_clearance_links=('link3',), blade_contact_z=-.03, **kwargs):
        self.contact_x_high = float(contact_x_high)
        self.contact_x_low = float(contact_x_low)
        self.contact_transition = float(contact_transition_deg)*DEG
        self.aim_high, self.aim_low = float(aim_high_deg)*DEG, float(aim_low_deg)*DEG
        self.aim_elev, self.aim_outward = float(aim_elev_deg)*DEG, float(aim_outward)
        self.contact_phi = float(phi_deg)*DEG
        self.self_clearance_weight = float(self_clearance_weight)
        self.self_clearance_margin = float(self_clearance_margin)
        self.fixture_clearance_weight = float(fixture_clearance_weight)
        self.fixture_clearance_margin = float(fixture_clearance_margin)
        self.fixture_clearance_links = tuple(fixture_clearance_links)
        self.blade_contact_z = float(blade_contact_z)
        if self.contact_transition <= 0 or self.aim_high <= self.aim_low:
            raise ValueError('Positive contact transition and aim_high > aim_low required')
        if self.self_clearance_weight < 0 or self.self_clearance_margin <= 0:
            raise ValueError('Nonnegative clearance weight and positive margin required')
        if self.fixture_clearance_weight < 0 or self.fixture_clearance_margin <= 0:
            raise ValueError('Nonnegative fixture weight and positive margin required')
        if not self.fixture_clearance_links or len(set(self.fixture_clearance_links)) != len(self.fixture_clearance_links):
            raise ValueError('Fixture links must be a nonempty list without duplicates')
        # The primary flat plate's longitudinal extent in the blade_tip frame,
        # from the unchanged jinx2 URDF; values outside it invent a contact face.
        if not -.0969 <= self.blade_contact_z <= -.0029:
            raise ValueError('blade_contact_z must lie on the flat blade face [-.0969, -.0029] m')
        super().__init__(env, **kwargs)
        self.cb[2] = self.blade_contact_z
        if self.self_clearance_weight:
            from toilet_seat_rl.tcp_self_clearance import ArmSelfClearance
            self.self_clearance = ArmSelfClearance(self.chain, base.ARM_URDF, device=self.dev, pairs='all')
        if self.fixture_clearance_weight:
            # Preserve the exact historical link3 path unless extra links are
            # explicitly requested by the new geometry ablation.
            if self.fixture_clearance_links != ('link3',):
                from toilet_seat_rl.tcp_fixture_clearance import FixtureClearance
                self.fixture_model = FixtureClearance(self.chain, base.ARM_URDF,
                    self.u.toilet_meta, links=self.fixture_clearance_links, device=self.dev)
                self.fixture_panels = self.fixture_model.panels
                return
            from toilet_seat_rl.reset_geometry import StartGeometry
            geometry = getattr(self.u, '_start_geometry', None)
            if geometry is None:
                geometry = StartGeometry(base.ARM_URDF, self.u.toilet_meta[0], self.dev)
            self.elbow_corners = torch.stack([points for name, points in geometry.parts if name == 'link3'])
            panels = [[node['bounds'] for node in meta['nodes']
                       if node['name'].startswith('panel__') and node['name'] != 'panel__entrance_door']
                      for meta in self.u.toilet_meta]
            width = max(1, max(len(row) for row in panels))
            self.fixture_panels = torch.full((self.n, width, 2, 3), 100., device=self.dev)
            self.fixture_panels[:, :, 1] += 1
            for row, values in enumerate(panels):
                if values:
                    self.fixture_panels[row, :len(values)] = torch.tensor(values, device=self.dev)

    def fixture_clearance(self, q_candidates):
        """Conservative signed world-AABB gap: full elbow shapes to real panels."""
        if hasattr(self, 'fixture_model'):
            return self.fixture_model.link_clearances(q_candidates, self.Rr, self.pr).amin(-1)
        n, count, _ = q_candidates.shape
        transform = self.l3chain.forward_kinematics(q_candidates.reshape(-1, 7)[:, :3]).get_matrix()
        transform = transform.reshape(n, count, 4, 4)
        local = torch.einsum('naij,ckj->nacki', transform[:, :, :3, :3], self.elbow_corners)+transform[:, :, None, None, :3, 3]
        world = torch.einsum('nij,nackj->nacki', self.Rr, local)+self.pr[:, None, None, None]
        low, high = world.amin(-2), world.amax(-2)
        panels = self.fixture_panels[:, None, None]
        gap = torch.maximum(panels[..., 0, :]-high[:, :, :, None],
                            low[:, :, :, None]-panels[..., 1, :]).amax(-1)
        return gap.amin((-1, -2))

    def elbow_cost(self, q_candidates):
        cost = super().elbow_cost(q_candidates)
        if self.self_clearance_weight:
            clearance = self.self_clearance.pair_clearances(q_candidates.reshape(-1, 7))
            intrusion = ((self.self_clearance_margin-clearance)/self.self_clearance_margin).clamp(0, 3)
            # Sum pairs so an invariant conservative overlap of rigid geometry
            # cannot hide a different, newly approaching movable-link pair.
            cost = cost+self.self_clearance_weight*intrusion.square().sum(-1).reshape(q_candidates.shape[:2])
        if self.fixture_clearance_weight:
            if hasattr(self, 'fixture_model'):
                cost = cost+self.fixture_clearance_weight*self.fixture_model.penalty(
                    q_candidates, self.Rr, self.pr, self.fixture_clearance_margin)
            else:
                clearance = self.fixture_clearance(q_candidates)
                intrusion = ((self.fixture_clearance_margin-clearance)/self.fixture_clearance_margin).clamp(0, 3)
                cost = cost+self.fixture_clearance_weight*intrusion.square()
        return cost

    def _build_sided_contacts(self):
        tables = []
        for row, meta in enumerate(self.u.toilet_meta):
            side = float(self.side[row])
            rest = float(self.th_hi.mean())
            normal = [0., side*math.cos(self.contact_phi), math.sin(self.contact_phi)]
            theta = rest*(1-torch.linspace(0, 1, 13))
            blend = ((self.contact_transition-theta)/self.contact_transition).clamp(0, 1)
            xs = self.contact_x_high+(self.contact_x_low-self.contact_x_high)*blend
            vertices = seat_vertices(meta)
            tables.append([sided_support(vertices, float(x), normal, side) for x in xs])
        self.ctab = torch.as_tensor(np.asarray(tables), dtype=torch.float32, device=self.dev)

    def contact(self, theta, offset):
        u, n = self.u, self.n
        w = ((self.th_hi-theta)/self.th_hi).clamp(0, 1)
        k = w*(self.ctab.shape[1]-1)
        k0 = k.floor().long().clamp(max=self.ctab.shape[1]-2)
        f = (k-k0)[:, None]
        ar = torch.arange(n, device=self.dev)
        C = self.ctab[ar, k0]*(1-f)+self.ctab[ar, k0+1]*f
        phi = torch.full_like(theta, self.contact_phi)
        nl = torch.stack([torch.zeros_like(phi), self.side*phi.cos(), phi.sin()], -1)
        Rs = u._seat_R(theta)
        Cw = (Rs @ C[:, :, None])[:, :, 0]+u._hinge
        shoulder = self.shoulder-Cw
        shoulder = shoulder/shoulder.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        h = shoulder.clone(); h[:, 2] = 0
        h = h/h.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        v = torch.cat([math.cos(self.aim_elev)*h[:, :2],
                       torch.full_like(h[:, :1], math.sin(self.aim_elev))], -1)
        blend = ((self.aim_high-theta)/(self.aim_high-self.aim_low)).clamp(0, 1)[:, None]
        aim = ((1-blend)*shoulder+blend*v+
               self.aim_outward*torch.sin(math.pi*blend)*self.side[:, None]*Rs[:, :, 1])
        aim = aim/aim.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        local_aim = (Rs.transpose(1, 2) @ aim[:, :, None])[:, :, 0]
        R = Rs @ tool_frame(nl, local_aim)
        nw = (Rs @ nl[:, :, None])[:, :, 0]
        return pose(R, Cw-offset*nw-(R @ self.cb.expand(n, 3)[:, :, None])[:, :, 0]), nw
