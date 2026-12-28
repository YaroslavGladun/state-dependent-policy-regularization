"""Small depth-conditioned diffusion transformer and depth behaviour policy."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import common as C


class DepthEncoder(nn.Module):
    def __init__(self, out=128):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(1,16,5,1,2),nn.SiLU(),
                  nn.Conv2d(16,32,3,2,1),nn.SiLU(),nn.Conv2d(32,64,3,2,1),nn.SiLU(),
                  nn.Conv2d(64,64,3,2,1),nn.SiLU(),nn.Flatten(),nn.Linear(64*(C.IMAGE_SIZE//8)**2,out),nn.SiLU())
    def forward(self, d): return self.conv(C.depth_float(d))


class DepthPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DepthEncoder()
        self.head = nn.Sequential(nn.Linear(128+C.PROPRIO_DIM,256),nn.SiLU(),
                                 nn.Linear(256,256),nn.SiLU(),nn.Linear(256,C.ACTION_DIM))
    def forward(self, d, p): return self.head(torch.cat([self.encoder(d),p],-1))
    def act(self, d, p, generator=None): return self(d,p).clamp(-1,1)


def time_embedding(t, dim):
    freqs = torch.exp(-math.log(10000)*torch.arange(dim//2,device=t.device)/(dim//2))
    x = t[:,None].float()*freqs[None]
    return torch.cat([x.cos(),x.sin()],-1)


class DiTBlock(nn.Module):
    def __init__(self, d=128, heads=4):
        super().__init__(); self.d=d; self.heads=heads
        self.norm1=nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.norm2=nn.LayerNorm(d,elementwise_affine=False,eps=1e-6)
        self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.Linear(d,4*d),nn.GELU(approximate='tanh'),nn.Linear(4*d,d))
        self.ada=nn.Sequential(nn.SiLU(),nn.Linear(d,6*d))
        nn.init.zeros_(self.ada[-1].weight);nn.init.zeros_(self.ada[-1].bias)
    def forward(self,x,c):
        s1,sc1,g1,s2,sc2,g2=self.ada(c).unsqueeze(1).chunk(6,dim=-1)
        z=self.norm1(x)*(1+sc1)+s1
        b,n,d=z.shape
        q,k,v=self.qkv(z).reshape(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        att=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d)
        x=x+g1*self.proj(att)
        return x+g2*self.ff(self.norm2(x)*(1+sc2)+s2)


class DepthDiT(nn.Module):
    def __init__(self, horizon=8, width=128, layers=3, diffusion_steps=100, sample_steps=10):
        super().__init__()
        self.horizon=horizon;self.width=width;self.diffusion_steps=diffusion_steps;self.sample_steps=sample_steps
        self.encoder=DepthEncoder(width)
        self.condition=nn.Sequential(nn.Linear(width+C.PROPRIO_DIM,width),nn.SiLU(),nn.Linear(width,width))
        self.t_embed=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.inp=nn.Linear(C.ACTION_DIM,width)
        self.position=nn.Parameter(torch.randn(1,horizon,width)*.02)
        self.blocks=nn.ModuleList([DiTBlock(width) for _ in range(layers)])
        self.norm=nn.LayerNorm(width,elementwise_affine=False,eps=1e-6)
        self.ada=nn.Sequential(nn.SiLU(),nn.Linear(width,2*width))
        self.out=nn.Linear(width,C.ACTION_DIM)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
        # Squared-cosine DDPM schedule (Nichol & Dhariwal), clipped beta.
        times=torch.linspace(0,1,diffusion_steps+1)
        abar=torch.cos((times+.008)/1.008*math.pi/2).square();abar=abar/abar[0]
        beta=(1-abar[1:]/abar[:-1]).clamp(max=.999)
        self.register_buffer('abar',(1-beta).cumprod(0))

    def encode(self,d,p): return self.condition(torch.cat([self.encoder(d),p],-1))
    def predict(self,x,t,cond):
        c=cond+self.t_embed(time_embedding(t,self.width));z=self.inp(x)+self.position
        for block in self.blocks:z=block(z,c)
        shift,scale=self.ada(c).unsqueeze(1).chunk(2,-1)
        return self.out(self.norm(z)*(1+scale)+shift)
    def loss(self,d,p,actions):
        t=torch.randint(0,self.diffusion_steps,(len(d),),device=d.device)
        noise=torch.randn_like(actions);alpha=self.abar[t,None,None]
        x=alpha.sqrt()*actions+(1-alpha).sqrt()*noise
        return F.mse_loss(self.predict(x,t,self.encode(d,p)),noise)
    @torch.no_grad()
    def sample(self,d,p,generator=None):
        cond=self.encode(d,p)
        x=torch.randn((len(d),self.horizon,C.ACTION_DIM),device=d.device,generator=generator)
        ts=torch.linspace(self.diffusion_steps-1,0,self.sample_steps,device=d.device).long()
        for j in range(len(ts)):
            t=ts[j];alpha=self.abar[t]
            eps=self.predict(x,t.expand(len(d)),cond)
            x0=((x-(1-alpha).sqrt()*eps)/alpha.sqrt()).clamp(-1,1)
            prev=self.abar[ts[j+1]] if j+1<len(ts) else torch.ones((),device=d.device)
            # Consistent DDIM direction after clipping the predicted clean sample.
            eps=(x-alpha.sqrt()*x0)/(1-alpha).sqrt()
            x=prev.sqrt()*x0+(1-prev).sqrt()*eps
        return x.clamp(-1,1)
    def act(self,d,p,generator=None):return self.sample(d,p,generator)[:,0]


def load_visual(path):
    ck=torch.load(path,map_location=C.DEVICE,weights_only=False)
    assert ck.get('image_size',64)==C.IMAGE_SIZE, 'Checkpoint image resolution mismatch'
    net=DepthDiT() if ck['kind']=='dit' else DepthPolicy()
    net.to(C.DEVICE).load_state_dict(ck['model']);net.eval()
    return net
