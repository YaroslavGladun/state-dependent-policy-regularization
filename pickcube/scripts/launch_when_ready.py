"""Wait for auxiliary training and isolated pilots, then execute the frozen suite."""
import json
import os
import signal
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));import common as C


def main():
    os.chdir(ROOT);started=time.monotonic();stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,halt);signal.signal(signal.SIGINT,halt)
    prerequisites=['runs/source_expert_selected','pilots/dit_quality_v2','pilots/direct_bc_quality_v2',
                   'pilots/frozen_encoder_smoke','pilots/state_smoke_v3','pilots/depth_smoke_v3','pilots/noisy_data_audit',
                   'pilots/ppo_kl_guard','pilots/eval_noise_smoke','pilots/reset_contact_v1_2']
    while True:
        pending=[x for x in prerequisites if not (ROOT/x/'complete.json').exists()]
        interrupted=[x for x in prerequisites if (ROOT/x/'interrupted.json').exists()]
        if interrupted:
            C.atomic_json(ROOT/'reports/status.json',{'state':'prerequisite_interrupted','runs':interrupted,'updated_unix':time.time()})
            raise RuntimeError(f'Interrupted prerequisites: {interrupted}')
        if stop or (ROOT/'STOP').exists():
            C.atomic_json(ROOT/'reports/status.json',{'state':'interrupted_before_suite','updated_unix':time.time()});return
        if not pending:break
        C.atomic_json(ROOT/'reports/status.json',{'state':'waiting_for_auxiliary_and_pilots','runner_pid':os.getpid(),
            'pending':pending,'elapsed_seconds':time.monotonic()-started,'updated_unix':time.time()})
        if time.monotonic()-started>4*3600:raise TimeoutError('Prerequisites did not complete in 4 hours')
        time.sleep(15)
    for x in prerequisites:assert json.loads((ROOT/x/'complete.json').read_text())['complete']
    assert (ROOT/'configs/frozen_manifest.json').exists()
    # No quality-dependent checkpoint or seed selection: the predeclared full
    # budgets are run and all outcomes retained, even if the source policy is weak.
    os.execv(str(ROOT/'.venv/bin/python'),[str(ROOT/'.venv/bin/python'),'scripts/run_suite.py'])


if __name__=='__main__':main()
