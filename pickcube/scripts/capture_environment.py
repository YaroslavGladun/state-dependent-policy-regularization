import hashlib
import importlib.metadata as md
import json
import platform
import subprocess
from pathlib import Path
import mani_skill

root=Path(__file__).resolve().parents[1]
task=Path(mani_skill.__file__).parent/'envs/tasks/tabletop/pick_cube.py'
meta={'python':platform.python_version(),'platform':platform.platform(),
      'packages':{x:md.version(x) for x in ['torch','mani_skill','sapien','gymnasium','numpy','scipy','matplotlib']},
      'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total','--format=csv,noheader'],text=True).strip(),
      'installed_task_path':str(task),'installed_task_sha256':hashlib.sha256(task.read_bytes()).hexdigest(),
      'environment_reuse':'read-only existing ../lerobot-benchmark/.venv; no package mutation',
      'packages_all':{d.metadata['Name']:d.version for d in md.distributions()}}
(root/'configs/environment.json').write_text(json.dumps(meta,indent=2)+'\n')
print(json.dumps({k:v for k,v in meta.items() if k!='packages_all'},indent=2))
