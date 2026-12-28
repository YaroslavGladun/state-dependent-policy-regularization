"""Freeze before a series starts; disclose any correction after a prior series."""
import hashlib
import json
import time
from pathlib import Path
root=Path(__file__).resolve().parents[1]
dest=root/'configs/frozen_manifest.json'
if dest.exists():raise RuntimeError('Already frozen; preserve and explicitly version amendments')
if list((root/'runs').glob('seed_*/eval/*/*/complete.json')):raise RuntimeError('Test results already exist')
cfg=json.loads((root/'configs/protocol.json').read_text())
if 'draft' in cfg['protocol_version']:raise RuntimeError('Inspect pilot, finalize protocol version first')
files=[root/'configs/protocol.json',root/'configs/environment.json',*sorted((root/'src').glob('*.py')),
       root/'tests/test_science.py',
       root/'scripts/run_suite.py',root/'scripts/summarize.py',root/'scripts/audit_dataset.py',root/'scripts/launch_when_ready.py',
       root/'scripts/freeze_protocol.py']
if cfg.get('technical_repeat_record'):
    files.append(root/cfg['technical_repeat_record'])
manifest={'frozen_unix':time.time(),'sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
          'selection':'fixed final checkpoints; no tuning or selection using test outcomes',
          'prior_series_correction_record':cfg.get('technical_repeat_record')}
dest.write_text(json.dumps(manifest,indent=2)+'\n');print(dest)
