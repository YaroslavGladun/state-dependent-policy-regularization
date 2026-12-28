"""A checkpoint cannot narrow the stall benchmark: StallSeatClose-v0 kwargs come only from configs/stall_benchmark.yaml.

stall_sources() extends protocol.simulation_sources() with the stall modules, so a stall report goes stale when any
code that shapes the stall simulation, or the recurrent student's forward pass it evaluates, changes.
"""
import hashlib
from pathlib import Path

from omegaconf import OmegaConf

from toilet_seat_rl.protocol import simulation_sources

ROOT=Path(__file__).resolve().parents[2]
ENV_ID='StallSeatClose-v0'
STALL_BENCHMARK=ROOT/'configs/stall_benchmark.yaml'
STALL_MANIFEST=ROOT/'assets/stalls/manifest.json'
STALL_MODULES=('stall_env.py','stall_assets.py','stall_protocol.py','stall_evaluate.py','stall_recurrent.py','assets.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment_kwargs(physics_seed,contact_debug=False):
    kw=OmegaConf.to_container(OmegaConf.load(STALL_BENCHMARK),resolve=True)
    kw.update(physics_seed=int(physics_seed),visual_dr=False,contact_debug=contact_debug)
    return kw


def stall_sources():
    sources=simulation_sources()
    for name in STALL_MODULES:
        path=ROOT/'src/toilet_seat_rl'/name;sources[str(path.relative_to(ROOT))]=sha(path)
    return sources


def stall_evaluation_matches_current_source(report_path):
    import json
    path=Path(report_path).with_name('provenance.json')
    if not path.exists():return False
    recorded=json.loads(path.read_text()).get('stall_source_sha256',{})
    return all(recorded.get(name)==digest for name,digest in stall_sources().items())
