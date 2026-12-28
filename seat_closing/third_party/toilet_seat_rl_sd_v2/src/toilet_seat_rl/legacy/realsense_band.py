"""The arm RealSense depth exactly as the real robot hands it to a policy (bcr_cpp_all; notes/real_depth_consumers.md):

    depth aligned to the colour camera (colour K), metres, 0 = no depth (no filters, no hole filling)
    -> DepthImageTools::ColorDepthFrame: 3-channel uint8 "colourised depth" that only encodes 0.35 .. 0.45 m
         d == 0                -> (0, 0, 0)          black
         d < 0.35 or d > 0.45  -> (0, 0, 150)        dark blue
         else v = uint8((d - 0.35) * 2550) -> (255, 255 - v, v)   yellow (0.35 m) .. magenta (0.45 m), 0.39 mm/level
    colourised at full resolution, then resized (bilinear) with the colour image to the policy input.

The sim renders depth from the colour camera pose (the same geometry as rs2::align) at 2x the policy resolution and adds
what the real D435 does to it before colourising:
  - range noise growing with z^2 (subpixel 0.08 px, f 385.68 px, baseline 50 mm: 0.66 mm at 0.4 m), 1 mm quantisation;
  - occlusion shadows: background pixels just LEFT of a nearer surface (seen by one IR camera only) have no depth;
    the shadow width is the disparity difference f B (1/z_near - 1/z_far);
  - dropout on the black tool/gripper (low IR return) and sparse speckle holes; nothing closer than 0.2 m.

'v3' (realistic_depth_v3) is the same idea fitted to REAL robot frames (runs/real_vs_sim/: 4061 band frames of the
seat-up dataset ~/.bcr_robot/datasets/SU_14.07.2026 vs simulated frames, same metrics):
  - occlusion shadows with the effective 65 mm baseline (50 mm IR pair + 15 mm colour-to-left-IR offset on the same
    side): real left-edge shadows are 36 px median at 640, = 604.7 * 0.065 * d(1/z);
  - tool holes from the real per-pixel hole frequency of the rigid tool (assets/depth/real_tool_hole_p.npy, 43 % of
    the tool footprint) thresholded with a smooth field that flips ~11 % of the tool's holes per frame, as on the robot;
  - min-Z 0.15 m (the near tool parts stay valid, their shadow makes the black wedge left of the tool, as on the robot);
  - no random speckle (real: ~1 tiny blob per frame); spatially correlated range noise (4 px cells at 640).

'v4' (realistic_depth_v4) = v3 + the EDGE behaviour of the real camera (runs/real_vs_sim/edges/ measured it against the
colour edges; runs/real_vs_sim/v4/calib.py fits this model with the same code): near-object edges displaced outward
(~+1 px left/right, ~0 top/bottom at 640), wobbling along the contour, jittering from frame to frame, with holes just
inside left (shadow bleed) and top/bottom edges. v1 / v3 are unchanged (checkpoints depend on them).
"""
import math
import os
from contextvars import ContextVar
from collections.abc import MutableMapping

import numpy as np
import torch
import torch.nn.functional as F

BAND_LO, BAND_HI = 0.35, 0.45
B_IR = 0.050                     # D435 stereo baseline (m)
F_IR = 385.68                    # depth camera fx at 640x480 (arm_camera.urdf.xacro)
SUBPIX = 0.08                    # stereo matching error (px)
MIN_Z = 0.20
B_EFF = 0.065                    # v3: occlusion-shadow baseline measured on real frames
MIN_Z_V3 = 0.15
TOOL_P_SCALE = 0.9               # v3: x real tool hole frequency (the scale the real-vs-sim comparison fitted)
ASSETS = str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'assets/depth')

CONTEXT = ContextVar('realsense_context',default=None)
_LEGACY_CONTEXT = {}


class ScopedContext(MutableMapping):
    def data(self):
        value = CONTEXT.get()
        return _LEGACY_CONTEXT if value is None else value
    def __getitem__(self,key): return self.data()[key]
    def __setitem__(self,key,value): self.data()[key] = value
    def __delitem__(self,key): del self.data()[key]
    def __iter__(self): return iter(self.data())
    def __len__(self): return len(self.data())


CTX = ScopedContext()


def prepare(env, dark_links=('tool_body', 'gripper', 'left_finger', 'right_finger')):
    """Remember the per-env segmentation ids of the black tool / gripper (low IR return -> depth holes)."""
    u = env.unwrapped
    lm = u.agent.robot.links_map
    ids = [[lm[n]._objs[i].entity.per_scene_id for n in dark_links if n in lm] for i in range(u.num_envs)]
    CTX.setdefault('dark', {})[u.num_envs] = torch.tensor(ids, device=u.device)      # (N, K), keyed by num_envs


def realistic_depth(d, seg=None, fx=None, rng=None):
    """d (N, H, W) metres from the colour pose (0 = background beyond far plane) -> RealSense-like depth (0 = hole)."""
    N, H, W = d.shape
    fx = fx if fx is not None else 604.713 * W / 640.0      # colour-image px: depth is aligned to colour
    valid = d > 1e-4
    # range noise ~ z^2 and 1 mm quantisation (Z16, depth units 1 mm)
    sigma = d * d * SUBPIX / (F_IR * B_IR)
    d = torch.where(valid, d + sigma * torch.randn_like(d), d)
    d = torch.round(d * 1000.0) / 1000.0
    hole = ~valid | (d < MIN_Z)
    # occlusion shadow: pixel p (far) is a hole if a nearer pixel q = p + s (s > 0, to its right) has a disparity
    # difference >= s:  fx B (1/z_q - 1/z_p) >= s
    inv = torch.where(valid, 1.0 / d.clamp(min=0.05), torch.zeros_like(d))
    smax = int(min(W // 4, fx * B_IR * (1 / MIN_Z - 1 / 2.0)) + 1)
    shadow = torch.zeros_like(hole)
    for s in range(1, smax):
        inv_q = F.pad(inv[:, :, s:], (0, s))                                  # value of the pixel s to the right
        shadow |= (fx * B_IR * (inv_q - inv) >= s) & (inv_q > 0)
    hole |= shadow
    # black tool / gripper: most pixels drop out, in blobs
    ids = CTX.get('dark', {}).get(N)
    if seg is not None and ids is not None:
        ids = ids.to(seg.device)                 # CPU sim: the camera tensors may live on another device than the env
        dark = (seg[..., None] == ids[:, None, None, :]).any(-1)
        blobs = F.interpolate((torch.rand(N, 1, H // 6 + 1, W // 6 + 1, device=d.device) < 0.7).float(),
                              size=(H, W), mode='nearest')[:, 0].bool()
        hole |= dark & blobs
    # sparse speckle holes
    spk = F.interpolate((torch.rand(N, 1, H // 3 + 1, W // 3 + 1, device=d.device) < 0.02).float(),
                        size=(H, W), mode='nearest')[:, 0].bool()
    hole |= spk
    return torch.where(hole, torch.zeros_like(d), d)


def _tool_p(H, W, device):
    """Real per-pixel hole probability of the rigid tool at (H, W) (0 outside the tool footprint)."""
    key = ('tool_p', H, W, str(device))
    if key not in CTX:
        p = torch.as_tensor(np.load(os.path.join(ASSETS, 'real_tool_hole_p.npy')).astype(np.float32))
        CTX[key] = F.interpolate(p[None, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0].to(device)
    return CTX[key]


def tool_holes(N, H, W, device, rho=0.94, cell=8, shift=3, tag=''):
    """(N, H, W) bool holes on the tool like the real camera's: P(hole) = TOOL_P_SCALE x the real per-pixel frequency,
    sampled with a uniform field that is smooth in space (white noise on a grid of `cell` px at 640 width) and AR(1) in
    time (rho per 15 Hz step: ~11 % of the tool's hole pixels flip per frame, as on the robot). Each env's map is shifted
    by up to +-shift px (at 640; the tool pose differs slightly between robots/sessions), redrawn about once per
    episode. State is kept per (N, H, W, device, tag), one step per call."""
    key = ('tool_field', N, H, W, str(device), tag)
    c = max(1, round(cell * W / 640))
    st = CTX.get(key)
    if st is None:
        st = CTX[key] = dict(g=torch.randn(N, 1, H // c + 2, W // c + 2, device=device),
                             sh=torch.randint(-shift, shift + 1, (N, 2), device=device))
    st['g'] = rho * st['g'] + (1 - rho ** 2) ** 0.5 * torch.randn_like(st['g'])
    redraw = torch.rand(N, device=device) < 1 / 200
    st['sh'] = torch.where(redraw[:, None], torch.randint(-shift, shift + 1, (N, 2), device=device), st['sh'])
    f = F.interpolate(st['g'], size=(H + 2 * c, W + 2 * c), mode='bilinear', align_corners=False)[:, 0, c:c + H, c:c + W]
    u = 0.5 * (1 + torch.erf(f / f.std(dim=(1, 2), keepdim=True).clamp(min=1e-6) / 2 ** 0.5))
    theta = torch.zeros(N, 2, 3, device=device)
    theta[:, 0, 0] = theta[:, 1, 1] = 1
    theta[:, 0, 2] = -2 * st['sh'][:, 1].float() / 640
    theta[:, 1, 2] = -2 * st['sh'][:, 0].float() / 480
    grid = F.affine_grid(theta, (N, 1, H, W), align_corners=False)
    p = F.grid_sample(_tool_p(H, W, device).expand(N, 1, H, W), grid, mode='bilinear', padding_mode='zeros',
                      align_corners=False)[:, 0]
    return u < TOOL_P_SCALE * p


def occlusion_shadow(d, valid, fB):
    """Pixel x is seen by one IR camera only if some valid pixel y > x on its row (to its right) has a disparity
    larger by at least y - x:  fB (1/z_y - 1/z_x) >= y - x  <=>  max_{y>x} (fB/z_y - y) >= fB/z_x - x.
    One reverse cumulative max per row (the same result as checking every shift s = y - x)."""
    W = d.shape[-1]
    a = fB / d.clamp(min=0.05) - torch.arange(W, device=d.device, dtype=d.dtype)
    a_valid = torch.where(valid, a, torch.full_like(a, -1e9))
    suf = torch.flip(torch.cummax(torch.flip(a_valid, [-1]), -1).values, [-1])     # max over y >= x
    suf = F.pad(suf[..., 1:], (0, 1), value=-1e9)                                   # max over y > x
    return valid & (suf >= a)


def realistic_depth_v3(d):
    """d (N, H, W) metres from the colour pose -> RealSense-like depth fitted to the real robot frames (module doc)."""
    N, H, W = d.shape
    fx = 604.713 * W / 640.0
    valid = d > 1e-4
    sigma = d * d * SUBPIX / (F_IR * B_IR)
    c = max(1, round(4 * W / 640))                  # spatially correlated range noise (SGM aggregates over windows)
    n = torch.randn(N, 1, H // c + 2, W // c + 2, device=d.device)
    n = F.interpolate(n, size=(H + 2 * c, W + 2 * c), mode='bilinear', align_corners=False)[:, 0, c:c + H, c:c + W]
    n = n / n.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    d = torch.where(valid, d + sigma * n, d)
    d = torch.round(d * 1000.0) / 1000.0
    hole = ~valid | (d < MIN_Z_V3)
    hole |= occlusion_shadow(d, valid, fx * B_EFF) | tool_holes(N, H, W, d.device)
    return torch.where(hole, torch.zeros_like(d), d)


# ----------------------------------------------------------------------------------------------------------------------
# v4 = v3 + the edge behaviour of the real D435 (runs/real_vs_sim/edges/, runs/real_vs_sim/v4/): real near-object edges
# in the band are displaced outward (~+1 px left/right, ~0 top/bottom), wobble along the contour, jitter from frame to
# frame and have holes / notches just inside them; v3 edges are as clean as ideal depth.
V4 = dict(
    fat_h=(0.3, 2.0),       # per-env mean outward displacement of near regions at left/right edges (px at 640), U(lo, hi);
                            # (1, 2) matches the real hook phase (+1 px measured), real lift shows ~0: the range covers both
    fat_v=(-0.35, 0.65),    # same at top/bottom edges
    # zero-mean displacement components (cell along y, cell along x, sigma, AR(1) rho per 15 Hz step), px at 640;
    # each = white noise on its grid, bilinear up, ~unit std. h moves left/right edges (rough along the contour, short
    # along x so that it decorrelates when the edge moves), v moves top/bottom edges
    h=((2, 4, 1.35, 0.97), (1, 4, 1.35, 0.97)),
    v=((16, 40, 2.0, 0.995),),
    amp=(2, 8, 0.98, 0.7),  # local amplitude of h: exp(tau G - tau^2) (cell y, cell x, rho, tau) -> heavy-tailed offsets
    drop=(4, 6, 0.85, 0.15),   # holes on the near side of top/bottom steps: (cell y, cell x, rho, P(hole))
    bleed=(8, 8, 0.8, 0.12, 3),  # on a fraction p of left edges the shadow eats the fattening + depth px: (cy, cx, rho, p, depth)
    rmax=6,                 # max |displacement| px at 640 (left/right edges)
    rmax_v=4,               # same for top/bottom edges
    gate=0.03,              # m: a depth step larger than this is an edge
    drop_w=4,               # px at 640: band on the near side of a step for the dropout
    redraw=1 / 200,         # per-step probability of redrawing an env's mean displacement (~ once per episode)
)


def _probit(p):
    p = min(max(float(p), 1e-9), 1 - 1e-9)
    return math.sqrt(2) * torch.erfinv(torch.tensor(2 * p - 1.0, dtype=torch.float64)).item()


def _ar_grid(st, name, shape, rho, device):
    g = st.get(name)
    if g is None or tuple(g.shape) != tuple(shape):
        g = st[name] = torch.randn(shape, device=device)
    else:
        g.mul_(rho).add_(torch.randn_like(g), alpha=(1 - rho * rho) ** 0.5)
    return g


def edge_fields(N, H, W, device, P=None, tag=''):
    """-> Dh, Dv, U, B (each (N, H, W)): the per-env random fields of realistic_depth_v4, one AR(1) step per call (state
    in CTX, keyed by (N, H, W, device, tag)). Dh, Dv = displacement in working px (+ = the near side grows) of steps
    along x / along y, before rounding (incl. a static +-0.5 px rounding dither per row / column); U = unit Gaussian
    for the dropout, B = unit Gaussian for the shadow bleed. Each component is white
    noise on its own grid, bilinear-upsampled to the finest grid and summed there (one more bilinear step to the image
    if that grid is coarser than 1 px)."""
    P = V4 if P is None else P
    key = ('edge_field_v4', N, H, W, str(device), tag)
    s = W / 640.0
    st = CTX.setdefault(key, {})
    (lo, hi), (lov, hiv) = P['fat_h'], P['fat_v']
    new = torch.stack([lo + (hi - lo) * torch.rand(N, device=device), lov + (hiv - lov) * torch.rand(N, device=device)], 1)
    # rounding dither of the integer displacement, per row for Dh / per column for Dv, redrawn with the mean (without
    # it a mean of e.g. 0.75 working px would always round to 1: at 320 width the fattening came out 0.25 px too big)
    dith = torch.cat([torch.rand(N, H, device=device), torch.rand(N, W, device=device)], 1) - 0.5
    if 'mean' not in st:
        st['mean'], st['dith'] = new, dith
    else:
        rd = torch.rand(N, device=device) < P['redraw']
        st['mean'] = torch.where(rd[:, None], new, st['mean'])
        st['dith'] = torch.where(rd[:, None], dith, st['dith'])
    cell = lambda c: max(1, round(c * s))  # noqa: E731
    am, dr, bl = P['amp'], P['drop'], P['bleed']
    comps = {}                     # (channel, cy, cx, rho) -> variance (components on the same working grid are merged)
    for ch, cy, cx, sig, rho in ([(0, *c) for c in P['h']] + [(1, *c) for c in P['v']] +
                                 [(2, am[0], am[1], am[3], am[2]), (3, dr[0], dr[1], 1.0, dr[2]),
                                  (4, bl[0], bl[1], 1.0, bl[2])]):
        k = (ch, cell(cy), cell(cx), rho)
        comps[k] = comps.get(k, 0.0) + (sig * (s if ch < 2 else 1.0)) ** 2
    cf = min(min(k[1], k[2]) for k in comps)
    gh, gw = H // cf + 2, W // cf + 2
    acc = [None] * 5
    for (ch, cy, cx, rho), var in comps.items():
        shp = (N, 1, gh if cy == cf else int(gh * cf / cy) + 2, gw if cx == cf else int(gw * cf / cx) + 2)
        g = _ar_grid(st, (ch, cy, cx, rho), shp, rho, device)
        sc = var ** 0.5 * (1.5 ** 0.5 if cy > 1 else 1.0) * (1.5 ** 0.5 if cx > 1 else 1.0)
        if shp[2:] != (gh, gw):            # scale on the small grid, then upsample
            g = F.interpolate(g * sc, size=(gh, gw), mode='bilinear', align_corners=False)
            acc[ch] = g if acc[ch] is None else acc[ch].add_(g)
        else:
            acc[ch] = g * sc if acc[ch] is None else acc[ch].add_(g, alpha=sc)
    a = torch.exp_(acc[2].sub_(am[3] ** 2))
    out = [acc[0].mul_(a).add_(st['mean'][:, 0, None, None, None] * s),
           acc[1].add_(st['mean'][:, 1, None, None, None] * s), acc[3], acc[4]]
    if cf > 1:
        out = list(F.interpolate(torch.cat(out, 1), size=(gh * cf, gw * cf), mode='bilinear',
                                 align_corners=False).split(1, 1))
    out = [o[:, 0, cf:cf + H, cf:cf + W] for o in out]
    out[0] = out[0] + st['dith'][:, :H, None]
    out[1] = out[1] + st['dith'][:, None, H:]
    return out


def edge_displace(d, D, dim, R, gate):
    """Move every depth step > gate along `dim` (2 = x, 1 = y) by the local D px: a pixel with D > 0 takes the nearest
    depth within round(D) px if that is nearer than itself by > gate (the near side spreads over the far side), a pixel
    with D < 0 the farthest within round(-D) px if that is farther by > gate (the far side spreads over the near side).
    Each pixel decides with its own D (near and far pixels never swap). d: metres (float16 on the GPU), invalid = a
    large value. One running min over the shifted copies along `dim` (2 R of them) multiplied by sign(D) does both."""
    if R < 1:
        return d
    n = d.shape[dim]
    r = torch.round(D.to(d.dtype)).clamp_(-R, R)
    sg = torch.sign(r)
    ar = r.abs_().to(torch.uint8)
    dh = d
    e = F.pad(dh[:, None], (R, R, 0, 0) if dim == 2 else (0, 0, R, R), mode='replicate')[:, 0]
    cm = sel = None
    for k in range(1, R + 1):
        a, b = e.narrow(dim, R + k, n) * sg, e.narrow(dim, R - k, n) * sg
        cm = torch.minimum(a, b) if cm is None else torch.minimum(torch.minimum(cm, a), b)
        sel = torch.where(ar == k, cm, cm if sel is None else sel)
    t = sel.mul_(sg)                      # D > 0: nearest within round(D); D < 0: farthest within round(-D)
    take = (t - dh).mul_(sg) < -gate      # nearer by > gate (D > 0) / farther by > gate (D < 0); False where D = 0
    return torch.where(take, t, d)


def _tool_holes_cached(N, H, W, device, rho=0.94, cell=8, shift=3, tag=''):
    """tool_holes (same model, same random draws per step) with each env's shifted hole-probability map cached as a
    Gaussian threshold and re-sampled only for the envs whose shift was redrawn (v3 keeps the original)."""
    key = ('tool_field_cached', N, H, W, str(device), tag)
    c = max(1, round(cell * W / 640))
    st = CTX.get(key)
    if st is None:
        st = CTX[key] = dict(g=torch.randn(N, 1, H // c + 2, W // c + 2, device=device),
                             sh=torch.randint(-shift, shift + 1, (N, 2), device=device))
    st['g'] = rho * st['g'] + (1 - rho ** 2) ** 0.5 * torch.randn_like(st['g'])
    redraw = torch.rand(N, device=device) < 1 / 200
    st['sh'] = torch.where(redraw[:, None], torch.randint(-shift, shift + 1, (N, 2), device=device), st['sh'])
    idx = torch.arange(N, device=device) if 'q' not in st else redraw.nonzero()[:, 0]
    if len(idx):
        theta = torch.zeros(len(idx), 2, 3, device=device)
        theta[:, 0, 0] = theta[:, 1, 1] = 1
        theta[:, 0, 2] = -2 * st['sh'][idx, 1].float() / 640
        theta[:, 1, 2] = -2 * st['sh'][idx, 0].float() / 480
        grid = F.affine_grid(theta, (len(idx), 1, H, W), align_corners=False)
        p = F.grid_sample(_tool_p(H, W, device).expand(len(idx), 1, H, W), grid, mode='bilinear',
                          padding_mode='zeros', align_corners=False)[:, 0]
        q = 2 ** 0.5 * torch.erfinv((2 * TOOL_P_SCALE * p - 1).clamp(-1, 1))      # u < s p  <=>  f / std < q
        if 'q' not in st:
            st['q'] = q
        else:
            st['q'][idx] = q
    f = F.interpolate(st['g'], size=(H + 2 * c, W + 2 * c), mode='bilinear', align_corners=False)[:, 0, c:c + H, c:c + W]
    return f < st['q'] * f.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)


def realistic_depth_v4(d, P=None, tag=''):
    """d (N, H, W) metres from the colour pose -> RealSense-like depth: v3 (range noise, shadows, tool holes, fitted to
    real frame statistics) + the real camera's EDGE behaviour, fitted to the real-vs-sim edge study at 640x480 after
    the robot codec chain (runs/real_vs_sim/v4/calib.py):
      - edge displacement: before the occlusion shadow every depth step > 3 cm is moved by D px along x (left / right
        edges) and along y (top / bottom): D = per-env mean (horizontal U(1, 2) px at 640: the near region is fatter, as
        on the robot; vertical ~0) + zero-mean fields (h: rough along the contour, short along x so it jitters when the
        edge moves; texture-like local amplitude -> heavy tails; v: smooth), AR(1) in time;
      - shadow bleed: on ~12 % of the left edges the occlusion shadow eats the fattening and 3 px more of the near
        surface (real left edges have holes just inside, right edges have far values there);
      - dropout: hole blobs on the near side (<= 4 px) of top / bottom steps.
    All px parameters are at 640 width and scale with W. Per-env temporal state lives in CTX (key (N, H, W, device,
    tag)), one step per call; works on CPU (float32) and GPU (float16 shifted copies)."""
    P = V4 if P is None else P
    N, H, W = d.shape
    s = W / 640.0
    fx = 604.713 * s
    dev = d.device
    BIGZ = 100.0
    valid = d > 1e-4
    Dh, Dv, U, B = edge_fields(N, H, W, dev, P, tag)
    R = int(round(P['rmax'] * s))
    x = torch.where(valid, d, torch.full_like(d, BIGZ))
    if d.is_cuda:
        x = x.half()                      # the displacement / edge band work in float16 on the GPU
    x = edge_displace(x, Dh, 2, R, P['gate'])
    x = edge_displace(x, Dv, 1, int(round(P.get('rmax_v', P['rmax']) * s)), P['gate'])
    # near side of a top/bottom step: a farther pixel within w px along y, and nearer along y than along x
    w = max(1, round(P['drop_w'] * s))
    xh = x
    xg = xh + P['gate']
    xp = F.pad(xh[:, None], (w, w, w, w), mode='replicate')[:, 0]
    mh = mv = xh
    eb = hfar = None
    for k in range(1, w + 1):
        mh = torch.maximum(torch.maximum(mh, xp[:, w:w + H, w + k:w + k + W]), xp[:, w:w + H, w - k:w - k + W])
        mv = torch.maximum(torch.maximum(mv, xp[:, w + k:w + k + H, w:w + W]), xp[:, w - k:w - k + H, w:w + W])
        hfar = mh > xg if hfar is None else hfar.logical_or_(mh > xg)
        fv = (mv > xg).logical_and_(~hfar)
        eb = fv if eb is None else eb.logical_or_(fv)
    valid = x < BIGZ / 2
    d = torch.where(valid, x.to(d.dtype), torch.zeros_like(d))
    # v3 from here: correlated z^2 range noise, 1 mm quantisation, min-Z, occlusion shadow, tool holes
    sigma = d * d * SUBPIX / (F_IR * B_IR)
    c = max(1, round(4 * s))
    nz = torch.randn(N, 1, H // c + 2, W // c + 2, device=dev)
    nz = F.interpolate(nz, size=(H + 2 * c, W + 2 * c), mode='bilinear', align_corners=False)[:, 0, c:c + H, c:c + W]
    nz = nz / nz.std(dim=(1, 2), keepdim=True).clamp(min=1e-6)
    d = torch.where(valid, d + sigma * nz, d)
    d = torch.round(d * 1000.0) / 1000.0
    hole = ~valid | (d < MIN_Z_V3)
    sh = occlusion_shadow(d, valid, fx * B_EFF)
    hole |= sh | _tool_holes_cached(N, H, W, dev, tag='v4' + tag)
    # shadow bleed into the near surface right of the shadow
    bl = P['bleed']
    Bm = R
    if bl[3] > 0 and Bm > 0:
        b = torch.where(B < _probit(bl[3]), torch.round(Dh.clamp(min=0) + bl[4] * s),
                        torch.zeros_like(B)).clamp_(0, Bm).to(torch.uint8)
        shp = F.pad(sh, (Bm, 0))
        for k in range(1, Bm + 1):
            hole |= (b >= k) & shp[..., Bm - k:Bm - k + W]
    # dropout blobs on the near side of top/bottom steps
    hole |= eb & (U < _probit(P['drop'][3])) & valid
    return torch.where(hole, torch.zeros_like(d), d)


def colorize(d, lo=BAND_LO, hi=BAND_HI):
    """(N, H, W) metres, 0 = hole -> (N, 3, H, W) float 0..255, the robot's colourised depth (RGB order as sent);
    lo/hi = the band (the robot's DepthImageTools::ColorDepthFrame uses 0.35 .. 0.45 m)."""
    v = torch.floor(((d - lo) * (255.0 / (hi - lo))).clamp(0, 255))
    inb = (d >= lo) & (d <= hi)
    r = torch.where(inb, torch.full_like(d, 255.0), torch.zeros_like(d))
    g = torch.where(inb, 255.0 - v, torch.zeros_like(d))
    b = torch.where(inb, v, torch.full_like(d, 150.0))
    img = torch.stack([r, g, b], 1)
    return torch.where((d <= 0)[:, None], torch.zeros_like(img), img)


def band_frame(obs, out_hw, realistic=True, bands=((BAND_LO, BAND_HI),), rgb=True, noise='v1'):
    """obs from a 'state+rgb+depth+segmentation' env rendered at 2x -> (N, 3*rgb + 3*len(bands), h, w) uint8:
    [RGB] + one colourised image per depth band (each like the robot's ColorDepthFrame, with its own range).
    noise: 'v1' = realistic_depth (the original hand-set model), 'v3' = realistic_depth_v3 (fitted to real frames),
    'v4' = realistic_depth_v4 (v3 + the real camera's edge displacement / wobble / jitter / edge holes)."""
    sd = obs['sensor_data']['arm_realsense']
    d = sd['depth'][..., 0].float() / 1000.0                                  # mm -> m
    seg = sd['segmentation'][..., 0] if 'segmentation' in sd else None
    if realistic:
        if noise == 'v4':
            d = realistic_depth_v4(d)
        elif noise == 'v3':
            d = realistic_depth_v3(d)
        else:
            d = realistic_depth(d, seg)
    parts = [sd['rgb'].permute(0, 3, 1, 2).float()] if rgb else []
    parts += [colorize(d, lo, hi) for lo, hi in bands]
    x = torch.cat(parts, 1)
    x = F.interpolate(x, size=out_hw, mode='bilinear', align_corners=False, antialias=True)
    return x.clamp(0, 255).round().to(torch.uint8)
