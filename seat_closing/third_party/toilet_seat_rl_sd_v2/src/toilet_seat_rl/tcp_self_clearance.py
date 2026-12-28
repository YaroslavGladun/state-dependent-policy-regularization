"""Batched conservative clearance for selected robot self-collision pairs.

Boxes are exact URDF boxes and enclosing boxes for cylinders/spheres. Separating
axes give a conservative clearance proxy, not exact mesh distance. The default
checks link2/link5 and base_platform/link4; ``pairs='all'`` checks every enabled
URDF primitive-link pair after adjacent/SRDF exclusions. Neither variant checks
the scene or replaces physical collision evaluation. This is an optional expert
cost, not a policy observation.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytorch_kinematics as pk
import torch
from scipy.spatial.transform import Rotation


def box_separation(center_a, rotation_a, half_a, center_b, rotation_b, half_b):
    """Signed separating-axis gap of oriented boxes; positive means disjoint.

    Last axes are xyz/(3,3). Leading axes broadcast. Degenerate cross products
    contribute no separating axis. For disjoint boxes the gap is a lower bound
    on Euclidean distance, suitable for a conservative margin penalty.
    """
    # Express the 15 SAT axes in box A's frame. The closed form avoids building
    # a (...,15,3) axis array for every pair in every nullspace candidate.
    relative = rotation_a.transpose(-1, -2) @ rotation_b
    absolute = relative.abs()
    delta = (rotation_a.transpose(-1, -2) @ (center_b-center_a).unsqueeze(-1)).squeeze(-1)
    gap_a = delta.abs()-half_a-(absolute @ half_b.unsqueeze(-1)).squeeze(-1)
    gap_b = (delta.unsqueeze(-2) @ relative).squeeze(-2).abs()-half_b-(absolute.transpose(-1, -2) @ half_a.unsqueeze(-1)).squeeze(-1)
    cross_projection = (delta.roll(-2, -1).unsqueeze(-1)*relative.roll(-1, -2)
                        -delta.roll(-1, -1).unsqueeze(-1)*relative.roll(-2, -2)).abs()
    cross_a = (half_a.roll(-1, -1).unsqueeze(-1)*absolute.roll(-2, -2)
               +half_a.roll(-2, -1).unsqueeze(-1)*absolute.roll(-1, -2))
    cross_b = (half_b.roll(-1, -1).unsqueeze(-2)*absolute.roll(-2, -1)
               +half_b.roll(-2, -1).unsqueeze(-2)*absolute.roll(-1, -1))
    norm2 = (1-relative.square()).clamp_min(0)
    cross_gap = (cross_projection-cross_a-cross_b)/norm2.clamp_min(1e-12).sqrt()
    cross_gap = cross_gap.masked_fill(norm2<1e-12, -torch.inf)
    return torch.cat([gap_a, gap_b, cross_gap.flatten(-2, -1)], -1).amax(-1)


class ArmSelfClearance:
    PAIRS = (('link2', 'link5'), ('base_platform_base_link', 'link4'))

    def __init__(self, chain, urdf_path, *, device='cpu', dtype=torch.float32, pairs=None):
        self.chain = chain
        self.device, self.dtype = torch.device(device), dtype
        urdf_path = Path(urdf_path)
        root = ET.parse(urdf_path).getroot()
        self.full_chain = pairs == 'all'
        if self.full_chain:
            # Include camera/fingers as well as the serial arm/tool chain, while
            # retaining the exact adjacent and SRDF Default collision exclusions.
            names = [link.get('name') for link in root.findall('link') if link.findall('collision')]
            excluded = {frozenset([joint.find('parent').get('link'), joint.find('child').get('link')])
                        for joint in root.findall('joint')}
            excluded |= {frozenset([row.get('link1'), row.get('link2')])
                         for row in ET.parse(urdf_path.with_suffix('.srdf')).getroot().findall('disable_collisions')
                         if row.get('reason') == 'Default'}
            self.pairs = tuple((a, b) for i, a in enumerate(names) for b in names[i+1:]
                               if frozenset([a, b]) not in excluded)
            self.chain = pk.build_chain_from_urdf(urdf_path.read_bytes()).to(device=self.device, dtype=dtype)
        else:
            self.pairs = self.PAIRS if pairs is None else tuple(tuple(pair) for pair in pairs)
        wanted = {link for pair in self.pairs for link in pair}
        boxes = {}
        for link in root.findall('link'):
            name = link.get('name')
            if name not in wanted: continue
            records = []
            for collision in link.findall('collision'):
                origin = collision.find('origin'); geometry = collision.find('geometry')[0]
                xyz = np.fromstring(origin.get('xyz', '0 0 0') if origin is not None else '0 0 0', sep=' ')
                rpy = np.fromstring(origin.get('rpy', '0 0 0') if origin is not None else '0 0 0', sep=' ')
                if geometry.tag == 'box': half = np.fromstring(geometry.get('size'), sep=' ')/2
                elif geometry.tag == 'cylinder':
                    half = np.array([float(geometry.get('radius'))]*2+[float(geometry.get('length'))/2])
                elif geometry.tag == 'sphere': half = np.full(3, float(geometry.get('radius')))
                else: raise ValueError(f'Unsupported collision primitive: {geometry.tag}')
                records.append((xyz, Rotation.from_euler('xyz', rpy).as_matrix(), half))
            boxes[name] = tuple(torch.tensor(np.stack([row[i] for row in records]),
                               device=self.device, dtype=dtype) for i in range(3))
        self.boxes = boxes

    def pair_clearances(self, q):
        q = torch.as_tensor(q, device=self.device, dtype=self.dtype)
        transforms = (self.chain.forward_kinematics(q) if self.full_chain else
                      self.chain.forward_kinematics(q, end_only=False))
        world = {}
        for name, (center, rotation, half) in self.boxes.items():
            T = transforms[name].get_matrix()
            world[name] = ((T[:, None, :3, :3] @ center[None, :, :, None]).squeeze(-1)+T[:, None, :3, 3],
                T[:, None, :3, :3] @ rotation[None], half)
        result = []
        for left, right in self.pairs:
            ca, ra, ha = world[left]; cb, rb, hb = world[right]
            shape = (len(q), len(ha), len(hb))
            gap = box_separation(ca[:, :, None].expand(*shape, 3), ra[:, :, None].expand(*shape, 3, 3),
                ha[None, :, None].expand(*shape, 3), cb[:, None].expand(*shape, 3),
                rb[:, None].expand(*shape, 3, 3), hb[None, None].expand(*shape, 3))
            result.append(gap.amin((1, 2)))
        return torch.stack(result, -1)

    def __call__(self, q):
        return self.pair_clearances(q).amin(-1)
