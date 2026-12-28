"""Optional multi-link fixture clearance for privileged expert planning.

Uses unchanged URDF collision corners and each stall's actual panel bounds,
including grab rails. World AABBs enclosing the robot shapes provide a
conservative signed separation proxy, not PhysX contact force or exact distance.
"""
import torch

from toilet_seat_rl.reset_geometry import StartGeometry

# Links rigidly fixed to a chain link with an identity origin in the jinx2 URDF (arm_camera_joint: link7 -> arm_camera_body),
# so their collision corners move with that chain link's FK.
FIXED_PARENT = {'arm_camera_body': 'link7'}


def clearance_penalty(clearances, margin, maximum_intrusion=3.):
    """Bounded, differentiable-away-from-edges cost summed across checked links."""
    if margin <= 0 or maximum_intrusion <= 0:
        raise ValueError('Positive clearance margin and maximum intrusion required')
    intrusion = ((float(margin)-clearances)/float(margin)).clamp(0., float(maximum_intrusion))
    return intrusion.square().sum(-1)


class FixtureClearance:
    def __init__(self, chain, urdf, metas, *, links=('link3',), device='cpu', dtype=torch.float32):
        self.chain, self.device, self.dtype = chain, torch.device(device), dtype
        self.links = tuple(links)
        if not self.links or len(set(self.links)) != len(self.links):
            raise ValueError('Fixture links must be a nonempty list without duplicates')
        geometry = StartGeometry(urdf, metas[0], self.device)
        self.corners, self.fk_link = {}, {link: FIXED_PARENT.get(link, link) for link in self.links}
        chain_names = set(chain.get_link_names())
        for link in self.links:
            points = [points for name, points in geometry.parts if name == link]
            if not points or self.fk_link[link] not in chain_names:
                raise ValueError(f'No nominal collision geometry/FK available for fixture link {link}')
            self.corners[link] = torch.stack(points).to(dtype=dtype)
        panels = [[node for node in meta['nodes'] if node['name'].startswith('panel__')
                   and node['name'] != 'panel__entrance_door'] for meta in metas]
        width = max(1, max(map(len, panels)))
        self.panels = torch.full((len(metas), width, 2, 3), 100., device=self.device, dtype=dtype)
        self.panels[:, :, 1] += 1
        self.panel_names = [[node['name'] for node in row] for row in panels]
        for row, values in enumerate(panels):
            if values:
                bounds = torch.tensor([node['bounds'] for node in values], device=self.device, dtype=dtype)
                if not torch.isfinite(bounds).all() or not (bounds[:, 1] >= bounds[:, 0]).all():
                    raise ValueError('Finite ordered nominal panel bounds required')
                self.panels[row, :len(values)] = bounds

    def link_clearances(self, q_candidates, root_rotation, root_position):
        """Return (environment, candidate, checked-link) signed separations."""
        if q_candidates.ndim != 3 or q_candidates.shape[-1] != 7:
            raise ValueError('Expected candidate joints with shape (environments, candidates, 7)')
        n, count, _ = q_candidates.shape
        if n != len(self.panels):
            raise ValueError('Candidate environment rows must match nominal scene metadata')
        transforms = self.chain.forward_kinematics(q_candidates.reshape(-1, 7), end_only=False)
        panels = self.panels[:, None, None]
        clearances = []
        for name in self.links:
            transform = transforms[self.fk_link[name]].get_matrix().reshape(n, count, 4, 4)
            local = torch.einsum('naij,ckj->nacki', transform[:, :, :3, :3], self.corners[name])+transform[:, :, None, None, :3, 3]
            world = torch.einsum('nij,nackj->nacki', root_rotation, local)+root_position[:, None, None, None]
            low, high = world.amin(-2), world.amax(-2)
            gap = torch.maximum(panels[..., 0, :]-high[:, :, :, None],
                                low[:, :, :, None]-panels[..., 1, :]).amax(-1)
            clearances.append(gap.amin((-1, -2)))
        return torch.stack(clearances, -1)

    def penalty(self, q_candidates, root_rotation, root_position, margin):
        return clearance_penalty(self.link_clearances(q_candidates, root_rotation, root_position), margin)
