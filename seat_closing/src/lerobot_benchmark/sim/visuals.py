"""Render-only appearance of the sd_v2 stalls: the vendored visual meshes are one flat grey mesh per stall, which a
policy trained on real restroom images has never seen. Here every stall's static visual mesh is split by the named node
boxes of its meta.json (material prefix + part name, e.g. `ceramic__bowl_body`, `chrome__valve`, `charcoal_rect__floor`,
`panel__back_panel_wall`) into a few appearance classes, each written once to a small GLB with planar UVs (metres), and
loaded with a PBR material (white glazed ceramic, chrome, tiled walls and floors from procedural textures, laminate
partitions). Physics is untouched: collision meshes, masses and friction are the vendored ones.

Nothing here is measured from the real sites; it only moves the sim images toward the look of the training data
(white ceramic on tiled walls over a darker tiled floor). See docs/notes/sim.md, "Fidelity gaps".
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lerobot_benchmark.paths import OUTPUTS

CACHE = OUTPUTS / "sim" / "cache" / "visual_v4"
TEXTURED = ("floor", "wall")
ENVIRONMENT_MARKERS = ("panel__", "grout__", "seam__", "tile__", "_trim", "wall_sealant", "door_hinge", "hinge_leaf",
                       "latch", "green_tape")


def is_floor(name: str) -> bool:
    return name.endswith("__floor") or name.startswith(("tile__floor", "grout__floor"))


def is_toilet_node(name: str) -> bool:
    """Bowl, flush valve and their fittings (what bcr_core's seat-task collision filter calls the toilet), as opposed
    to walls, partitions, the door, their hardware and the floor."""
    if is_floor(name):
        return False
    return not any(marker in name for marker in ENVIRONMENT_MARKERS)


def is_flush_valve_node(name: str) -> bool:
    """The chrome flush-valve hardware and its pipes (valve, handle, cap, spud, stop, supply, tailpiece, wall pipe,
    rosette, vacuum breaker, unions): toilet nodes by `is_toilet_node`, but NOT named by the robot's seat-task filter
    (bcr_core `LinkIsToiletPart` = ToiletBowl | ToiletLid | ToiletSeat | ToiletRoot). The bowl's own chrome (bolt caps,
    wall-mount caps) is not valve hardware."""
    if not is_toilet_node(name) or not name.startswith("chrome__"):
        return False
    return not any(marker in name for marker in ("bolt_cap", "mount_cap"))


def appearance_class(name: str) -> str:
    prefix, part = name.split("__", 1)
    if is_floor(name):
        return "floor"
    if prefix in ("ceramic", "blue_ceramic"):
        return "ceramic"
    if prefix == "chrome":
        return "chrome"
    if prefix in ("rubber", "dark_water", "green_tape", "seam"):
        return "dark"
    if prefix in ("seat", "black_seat"):
        return "seat_fixture"                       # hinge posts / barrel that stay on the bowl
    if prefix == "panel":
        if "wall" in part or part.startswith("back_panel"):
            return "wall"
        if "accessory" in part or "bracket" in part or "support" in part:
            return "steel"
        return "partition"
    return "partition"


@dataclass
class Look:
    """Per-stall appearance, drawn deterministically from the stall id (so a stall always looks the same)."""
    floor: str
    wall_tile: float            # wall tile edge, m
    wall_colour: tuple
    partition_colour: tuple
    black_seat: bool
    floor_name: str


FLOORS = {      # name fragment -> (pattern, colour a, colour b, tile edge m)
    "black_marble": ("tile", (0.035, 0.035, 0.04), (0.012, 0.012, 0.012), 0.60),
    "charcoal_rect": ("tile", (0.10, 0.10, 0.105), (0.04, 0.04, 0.04), 0.60),
    "charcoal": ("tile", (0.11, 0.11, 0.115), (0.045, 0.045, 0.045), 0.30),
    "checker": ("checker", (0.80, 0.80, 0.78), (0.03, 0.03, 0.03), 0.30),
    "beige_mosaic": ("tile", (0.62, 0.55, 0.44), (0.35, 0.31, 0.26), 0.05),
    "green_border_mosaic": ("tile", (0.55, 0.60, 0.50), (0.25, 0.32, 0.25), 0.05),
    "blue_tiles": ("tile", (0.25, 0.36, 0.52), (0.60, 0.62, 0.64), 0.20),
    "blue_vinyl": ("speckle", (0.22, 0.30, 0.42), (0.28, 0.36, 0.48), 1.0),
    "cream_square": ("tile", (0.72, 0.68, 0.58), (0.45, 0.42, 0.37), 0.30),
    "cream_stripe": ("tile", (0.72, 0.68, 0.58), (0.36, 0.26, 0.18), 0.45),
    "gray_rect": ("tile", (0.42, 0.42, 0.43), (0.22, 0.22, 0.22), 0.60),
    "gray_square": ("tile", (0.45, 0.45, 0.46), (0.24, 0.24, 0.24), 0.30),
    "concrete": ("speckle", (0.38, 0.38, 0.37), (0.46, 0.46, 0.45), 1.0),
    "teal_concrete": ("speckle", (0.25, 0.38, 0.38), (0.32, 0.44, 0.44), 1.0),
    "silver_vinyl": ("speckle", (0.50, 0.51, 0.52), (0.58, 0.59, 0.60), 1.0),
    "slate": ("tile", (0.16, 0.17, 0.19), (0.07, 0.07, 0.08), 0.40),
    "terrazzo": ("speckle", (0.62, 0.60, 0.56), (0.30, 0.28, 0.26), 1.0),
    "tile": ("tile", (0.19, 0.19, 0.20), (0.09, 0.09, 0.09), 0.30),          # the measured stall: dark square tiles
}


def stall_look(stall: str, meta: dict) -> Look:
    names = [n["name"] for n in meta["nodes"]]
    floor_name = next((n.split("__")[0] for n in names if n.endswith("__floor")), "tile")
    key = next((k for k in FLOORS if floor_name.startswith(k)), "tile")
    rng = np.random.default_rng(int(hashlib.sha256(stall.encode()).hexdigest()[:8], 16))
    shade = rng.uniform(0.48, 0.80)
    warm = rng.uniform(-0.03, 0.03)
    wall = (shade + warm, shade, shade - warm)
    tile = float(rng.choice([0.10, 0.15, 0.20, 0.30]))
    part = float(rng.uniform(0.22, 0.62))
    tint = rng.uniform(-0.04, 0.04, 3)
    return Look(floor=key, wall_tile=tile, wall_colour=wall, partition_colour=tuple(np.clip(part + tint, 0.05, 0.95)),
                black_seat=any(n.startswith("black_seat__") for n in names), floor_name=floor_name)


def _texture(pattern: str, a, b, pixels: int = 256, grout: float = 0.02, seed: int = 0) -> np.ndarray:
    """One repeat period as uint8 RGBA. tile: colour a with a grout line of colour b; checker: 2x2 a/b; speckle: a/b noise."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    img = np.empty((pixels, pixels, 3))
    if pattern == "tile":
        img[:] = a * (1 + 0.04 * rng.standard_normal((pixels, pixels, 1)))
        g = max(1, int(round(grout * pixels)))
        img[:g] = b
        img[:, :g] = b
    elif pattern == "checker":
        h = pixels // 2
        img[:] = a
        img[:h, h:] = b
        img[h:, :h] = b
    else:
        coarse = rng.random((pixels // 4, pixels // 4, 1)).repeat(4, 0).repeat(4, 1)
        fine = rng.random((pixels, pixels, 1))
        img[:] = a + (b - a) * (0.5 * coarse + 0.5 * fine)
    rgba = np.concatenate([np.clip(img, 0, 1), np.ones((pixels, pixels, 1))], -1)
    return (rgba * 255).round().astype(np.uint8)


def _planar_uv(vertices: np.ndarray, normals: np.ndarray, period: float) -> np.ndarray:
    """UV in tile periods from the two world axes most orthogonal to the vertex normal."""
    axis = np.abs(normals).argmax(1)
    uv = np.empty((len(vertices), 2))
    for k, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        m = axis == k
        uv[m] = vertices[m][:, [i, j]] / period
    return uv


def uv_period(cls: str, look: Look) -> float:
    """Metres per texture repeat of an appearance class (baked into the cached mesh UVs)."""
    if cls == "floor":
        pattern, _, _, edge = FLOORS[look.floor]
        return 2 * edge if pattern == "checker" else edge
    if cls == "wall":
        return look.wall_tile
    return 1.0


def build_parts(stall: str, stall_dir: Path, meta: dict, look: Look) -> list[tuple[Path, str]]:
    """Split static_visual.glb by node boxes into one GLB per appearance class (cached). -> [(file, class)]."""
    import trimesh
    out = CACHE / stall
    index = out / "parts.json"
    if index.exists():
        return [(out / f, c) for f, c in json.loads(index.read_text())]
    out.mkdir(parents=True, exist_ok=True)
    scene = trimesh.load(stall_dir / meta["files"].get("static_visual", "static_visual.glb"))
    mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else trimesh.util.concatenate(tuple(scene.dump()))
    centroid = mesh.triangles_center
    best = np.full(len(centroid), np.inf)
    label = np.full(len(centroid), "partition", dtype=object)
    for node in meta["nodes"]:
        lo, hi = np.asarray(node["bounds"], float)
        inside = ((centroid >= lo - 2e-3) & (centroid <= hi + 2e-3)).all(1)
        volume = float(np.prod(np.maximum(hi - lo, 1e-3)))
        take = inside & (volume < best)
        best[take] = volume
        label[take] = appearance_class(node["name"])
    parts = []
    for cls in sorted(set(label)):
        faces = np.nonzero(label == cls)[0]
        sub = mesh.submesh([faces], append=True, repair=False)
        if cls in TEXTURED:
            # split vertices per face so planar UVs do not smear across box edges (few faces: flat slabs)
            v = sub.vertices[sub.faces].reshape(-1, 3)
            n = np.repeat(sub.face_normals, 3, axis=0)
            flat = trimesh.Trimesh(v, np.arange(len(v)).reshape(-1, 3), vertex_normals=n, process=False)
            flat.visual = trimesh.visual.TextureVisuals(uv=_planar_uv(v, n, uv_period(cls, look)))
        else:
            flat = trimesh.Trimesh(sub.vertices, sub.faces, process=False)      # indexed, no vertex colours, no UVs
            flat.merge_vertices()
        name = f"{cls}.glb"
        flat.export(out / name)
        parts.append((name, cls))
    index.write_text(json.dumps(parts))
    return [(out / f, c) for f, c in parts]


def make_material(cls: str, look: Look, stall: str):
    """sapien RenderMaterial of an appearance class (UVs are in metres, textures repeat every tile)."""
    import sapien

    def tex(pattern, a, b, period, grout=0.02):
        seed = int(hashlib.sha256(f"{stall}{cls}".encode()).hexdigest()[:6], 16)
        img = _texture(pattern, a, b, grout=grout, seed=seed)       # one repeat period (the mesh UVs are in periods)
        return sapien.render.RenderTexture2D(np.ascontiguousarray(img), "R8G8B8A8Unorm", mipmap_levels=6,
                                             filter_mode="linear", address_mode="repeat", srgb=True)

    m = sapien.render.RenderMaterial()
    if cls == "ceramic":
        m.base_color, m.roughness, m.metallic, m.specular = [0.93, 0.93, 0.91, 1], 0.12, 0.0, 0.8
    elif cls == "chrome":
        m.base_color, m.roughness, m.metallic, m.specular = [0.50, 0.51, 0.52, 1], 0.30, 1.0, 0.9
    elif cls == "steel":
        m.base_color, m.roughness, m.metallic, m.specular = [0.62, 0.63, 0.64, 1], 0.35, 0.9, 0.6
    elif cls == "dark":
        m.base_color, m.roughness, m.metallic, m.specular = [0.05, 0.05, 0.05, 1], 0.6, 0.0, 0.3
    elif cls == "seat_fixture":
        c = 0.03 if look.black_seat else 0.90
        m.base_color, m.roughness, m.metallic, m.specular = [c, c, c * 0.98, 1], 0.25, 0.0, 0.6
    elif cls == "floor":
        pattern, a, b, period = FLOORS[look.floor]
        m.base_color, m.roughness, m.metallic, m.specular = [1, 1, 1, 1], 0.35, 0.0, 0.5
        m.base_color_texture = tex(pattern, a, b, period, grout=0.012)
    elif cls == "wall":
        grout = tuple(0.55 * c for c in look.wall_colour)
        m.base_color, m.roughness, m.metallic, m.specular = [1, 1, 1, 1], 0.25, 0.0, 0.5
        m.base_color_texture = tex("tile", look.wall_colour, grout, look.wall_tile, grout=0.025)
    else:
        m.base_color, m.roughness, m.metallic, m.specular = [*look.partition_colour, 1], 0.5, 0.0, 0.4
    return m


def seat_material_values(look: Look) -> dict:
    c = 0.035 if look.black_seat else 0.92
    return dict(base_color=[c, c, c * 0.985, 1.0], roughness=0.22, metallic=0.0, specular=0.7)
