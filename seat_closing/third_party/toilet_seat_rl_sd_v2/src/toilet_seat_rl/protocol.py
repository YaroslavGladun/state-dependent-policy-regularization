"""A checkpoint cannot narrow the independent evaluation distribution."""
from pathlib import Path
import hashlib
import json

from omegaconf import OmegaConf


BENCHMARK=Path(__file__).resolve().parents[2]/'configs/benchmark.yaml'


def simulation_sources():
    """Code whose changes invalidate cached policy/physics evaluation."""
    root=BENCHMARK.parent.parent
    package=root/'src/toilet_seat_rl'
    names=('protocol.py','env.py','depth.py','preprocessing.py','reset_geometry.py',
           'teacher_features.py','auxiliary.py','checkpoints.py','rewards.py','evaluate.py')
    paths=[package/name for name in names]+list((package/'legacy').glob('*.py'))
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def evaluation_matches_current_source(report_path):
    path=Path(report_path).with_name('provenance.json')
    if not path.exists():return False
    recorded=json.loads(path.read_text()).get('source_sha256',{})
    return all(recorded.get(name)==digest for name,digest in simulation_sources().items())


def environment_kwargs(physics_seed,contact_debug=False):
    kw=OmegaConf.to_container(OmegaConf.load(BENCHMARK),resolve=True)
    kw.update(physics_seed=int(physics_seed),visual_dr=False,contact_debug=contact_debug)
    return kw
