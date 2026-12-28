"""Environment-owned RealSense temporal noise; depth is the only image input."""
from contextlib import contextmanager

import torch

from toilet_seat_rl import env as registration
import realsense_band as RB


class DepthProcessor:
    def __init__(self,env=None,out_hw=(120,160),bands=((.35,.45),(.45,1.5)),noise='v3',noise_seed=0):
        self.context = {}
        self.out_hw,self.bands,self.noise = tuple(out_hw),tuple(bands),noise
        self.mixture = None
        self.seed_offset={'v3':3_000_000,'v4':4_000_000,'mix_v3_v4':5_000_000}.get(noise,0)
        self.noise_seed = int(noise_seed)+self.seed_offset
        self.generators = {}
        self.rng_device = torch.device('cpu')
        if env is not None:
            with self.scope(): RB.prepare(env)

    @contextmanager
    def scope(self,context=None):
        token = RB.CONTEXT.set(self.context if context is None else context)
        try: yield
        finally: RB.CONTEXT.reset(token)

    @contextmanager
    def rng_scope(self,device):
        """Adapt the legacy torch.rand calls to this sensor's private generators."""
        device=torch.device(device)
        devices=[] if device.type=='cpu' else [device.index if device.index is not None else torch.cuda.current_device()]
        if 'cpu' not in self.generators:self.generators['cpu']=torch.Generator().manual_seed(self.noise_seed)
        cpu=self.generators['cpu']
        cuda=None
        if devices:
            key=f'cuda:{devices[0]}'
            if key not in self.generators:self.generators[key]=torch.Generator(device=key).manual_seed(self.noise_seed)
            cuda=self.generators[key]
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(cpu.get_state())
            if cuda is not None:torch.cuda.set_rng_state(cuda.get_state(),devices[0])
            try:yield
            finally:
                cpu.set_state(torch.get_rng_state())
                if cuda is not None:cuda.set_state(torch.cuda.get_rng_state(devices[0]))

    def reset(self,ids,seed=None):
        if seed is not None:
            self.noise_seed=int(seed)+self.seed_offset
            self.generators.clear()
            self.mixture=None
        with self.rng_scope(self.rng_device):self._reset_fields(ids)

    def _reset_fields(self,ids):
        if self.mixture is not None:
            self.mixture[ids] = torch.rand(len(ids),device=self.mixture.device)<.5
        # Draw fresh temporal fields only for the environments being reset.
        for key,state in list(self.context.items()):
            if not isinstance(key,tuple) or key[0] not in ('tool_field','tool_field_cached','edge_field_v4'):
                continue
            kind,n,h,w,device,tag = key
            if len(ids)==n:
                del self.context[key]
                continue
            fresh = {k:v for k,v in self.context.items() if isinstance(k,tuple) and k[0]=='tool_p'}
            with self.scope(fresh):
                fn = {'tool_field':RB.tool_holes,'tool_field_cached':RB._tool_holes_cached,'edge_field_v4':RB.edge_fields}[kind]
                fn(len(ids),h,w,device,tag=tag)
            new = fresh[(kind,len(ids),h,w,device,tag)]
            for name,value in new.items():
                state[name][ids] = value

    def frame(self,obs):
        self.rng_device=obs['sensor_data']['arm_realsense']['depth'].device
        with self.scope(),self.rng_scope(self.rng_device):
            def make(noise):
                return RB.band_frame(obs,self.out_hw,bands=self.bands,rgb=False,noise=noise)
            if self.noise=='mix_v3_v4':
                v3,v4 = make('v3'),make('v4')
                if self.mixture is None:
                    self.mixture = torch.rand(len(v3),device=v3.device)<.5
                return torch.where(self.mixture[:,None,None,None],v4,v3)
            return make(self.noise)
