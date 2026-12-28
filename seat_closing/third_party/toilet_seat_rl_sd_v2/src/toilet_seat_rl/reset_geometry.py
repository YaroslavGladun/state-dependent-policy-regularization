"""Conservative collision-free initial-pose sampling against the measured panels.

No rollout outcomes enter eligibility. Sampling retains the configured proposal
distribution conditioned on primitive geometry fitting inside the fixed room.
"""
import itertools
import xml.etree.ElementTree as ET

import numpy as np
import pytorch_kinematics as pk
import torch
from scipy.spatial.transform import Rotation


class StartGeometry:
    def __init__(self, urdf, meta, device):
        self.chain = pk.build_chain_from_urdf(urdf.read_bytes()).to(dtype=torch.float32,device=str(device))
        self.parts = []
        signs = np.array(list(itertools.product([-1,1],repeat=3)))
        for link in ET.parse(urdf).getroot().findall('link'):
            for c in link.findall('collision'):
                o = c.find('origin');g = c.find('geometry')[0]
                xyz = np.fromstring(o.get('xyz','0 0 0') if o is not None else '0 0 0',sep=' ')
                rpy = np.fromstring(o.get('rpy','0 0 0') if o is not None else '0 0 0',sep=' ')
                if g.tag == 'box':
                    half = np.fromstring(g.get('size'),sep=' ')/2
                elif g.tag == 'cylinder':
                    half = np.array([float(g.get('radius'))]*2+[float(g.get('length'))/2])
                elif g.tag == 'sphere':
                    half = np.full(3,float(g.get('radius')))
                else:
                    raise ValueError(f'Unsupported start collision primitive: {g.tag}')
                pts = (signs*half) @ Rotation.from_euler('xyz',rpy).as_matrix().T+xyz
                self.parts.append((link.get('name'),torch.tensor(pts,dtype=torch.float32,device=device)))
        self.panels = [(n['name'],torch.tensor(n['bounds'],device=device)) for n in meta['nodes']
                       if n['name'].startswith('panel__') and n['name']!='panel__entrance_door']

    def valid(self,p,yaw,qpos):
        fk = self.chain.forward_kinematics(qpos)
        lows, highs = [], []
        c,s = yaw.cos()[:,None],yaw.sin()[:,None]
        for name,points in self.parts:
            t = fk[name].get_matrix()
            v = torch.einsum('nij,kj->nki',t[:,:3,:3],points)+t[:,None,:3,3]
            w = torch.stack([c*v[:,:,0]-s*v[:,:,1],s*v[:,:,0]+c*v[:,:,1],v[:,:,2]],-1)+p[:,None]
            lows.append(w.amin(1));highs.append(w.amax(1))
        lo,hi = torch.stack(lows,1),torch.stack(highs,1)
        bad = torch.zeros(len(p),dtype=torch.bool,device=p.device)
        for name,b in self.panels:
            overlap = ((hi > b[0]-.002)&(lo < b[1]+.002)).all(-1)
            # Also reject geometry entirely beyond a partition (no teleporting an
            # initial blade to the other side of a wall without touching its skin).
            if 'right_panel' in name or 'left_panel' in name:
                within_xz = ((hi[:,:,0] > b[0,0])&(lo[:,:,0] < b[1,0])&
                             (hi[:,:,2] > b[0,2])&(lo[:,:,2] < b[1,2]))
                outside = hi[:,:,1] > b[0,1]-.002 if 'right_panel' in name else lo[:,:,1] < b[1,1]+.002
                overlap |= within_xz & outside
            bad |= overlap.any(-1)
        return ~bad
