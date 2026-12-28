"""Bounded, durable experiment queue. Re-running skips only completed jobs.

Failed/interrupted outputs are never silently reused or overwritten. Use a new
attempt directory after diagnosing a failure, and record the change in the log.
"""
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));import common as C
PY=str(ROOT/'.venv/bin/python')


def jobs(cfg):
    assert cfg['horizon']==50 and cfg['image_size']==C.IMAGE_SIZE
    assert cfg['test_envs_per_batch']==64 and cfg['development_batch_seeds']==[100000,100001]
    test_seeds=cfg['test_batch_seeds']
    assert test_seeds==list(range(test_seeds[0],test_seeds[0]+len(test_seeds)))
    jobs=[]
    def add(name,script,args,out,deps=(),timeout=7200):
        jobs.append({'name':name,'cmd':[PY,script,*map(str,args),'--out',out],
                     'out':out,'deps':list(deps),'timeout':timeout})
    add('source_demos','src/collect_demos.py',['--expert','runs/source_expert_selected/latest.pt','--episodes',cfg['source_demonstrations'],
        '--behavior-noise',cfg['source_behavior_noise']],
        'data/source_demos',['runs/source_expert_selected'])
    add('source_audit','scripts/audit_dataset.py',['--data','data/source_demos'],
        'data/source_demos_audit',['data/source_demos'])
    for seed in cfg['seeds']:
        base=f'runs/seed_{seed}'
        add(f'direct_bc_{seed}','src/train_bc.py',['--data','data/source_demos','--seed',seed,'--updates',cfg['direct_depth_bc_updates']],
            base+'/direct_bc',['data/source_demos_audit'])
        add(f'dit_{seed}','src/train_dit.py',['--data','data/source_demos','--seed',seed,'--updates',cfg['dit_updates'],
            '--encoder-checkpoint',base+'/direct_bc/latest.pt','--freeze-encoder'],
            base+'/dit',['data/source_demos_audit',base+'/direct_bc'])
    for seed in cfg['seeds']:
        base=f'runs/seed_{seed}'
        add(f'state_distill_{seed}','src/train_distill.py',['--kind','state','--teacher',base+'/dit/latest.pt','--seed',seed,
            '--iterations',cfg['state_distillation_iterations'],'--envs',cfg['distillation_envs'],
            '--rollout',cfg['distillation_rollout'],'--updates',cfg['distillation_updates_per_iteration']],base+'/state_distill',[base+'/dit'])
    for variant in ['ppo_anchor','ppo_no_anchor','ppo_scratch']:
        for seed in cfg['seeds']:
            base=f'runs/seed_{seed}'
            args=['--seed',seed,'--steps',cfg['ppo_steps']];deps=[]
            if variant!='ppo_scratch':args+=['--init',base+'/state_distill/latest.pt'];deps=[base+'/state_distill']
            if variant=='ppo_anchor':args+=['--anchor',cfg['ppo_anchor_coefficient']]
            add(f'{variant}_{seed}','src/train_ppo.py',args,base+'/'+variant,deps)
    for variant,parent,behavior in [('depth_dagger','ppo_anchor','dagger'),
                                    ('depth_bc','ppo_anchor','teacher'),
                                    ('depth_no_ppo','state_distill','dagger')]:
        for seed in cfg['seeds']:
            base=f'runs/seed_{seed}'
            add(f'{variant}_{seed}','src/train_distill.py',['--kind','depth','--teacher',base+'/'+parent+'/latest.pt',
                 '--seed',seed,'--behavior',behavior,'--iterations',cfg['depth_distillation_iterations'],
                 '--envs',cfg['distillation_envs'],'--rollout',cfg['distillation_rollout'],
                 '--updates',cfg['distillation_updates_per_iteration']],
                base+'/'+variant,[base+'/'+parent],timeout=10800)
    # No test evaluation starts before all attempted training jobs have finished.
    for seed in cfg['seeds']:
        base=f'runs/seed_{seed}'
        for variant in ['dit','direct_bc','state_distill','ppo_anchor','ppo_no_anchor','ppo_scratch',
                        'depth_dagger','depth_bc','depth_no_ppo']:
            conditions=cfg['sensor_conditions'] if variant in ['dit','direct_bc','depth_dagger','depth_bc','depth_no_ppo'] else ['clean']
            for condition in conditions:
                add(f'eval_{variant}_{seed}_{condition}','src/evaluate.py',
                    ['--checkpoint',base+'/'+variant+'/latest.pt','--seed',seed,'--policy',variant,'--condition',condition,
                     '--batch-seed',test_seeds[0],'--batches',len(test_seeds)],
                    base+'/eval/'+variant+'/'+condition,[base+'/'+variant],timeout=1800)
    return jobs


def check_frozen(manifest):
    for name,sha in manifest['sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f'Frozen file changed: {name}. Diagnose and version explicitly.')


def main():
    os.chdir(ROOT)
    lock=(ROOT/'reports/suite.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('A suite runner is already active')
    manifest=json.loads((ROOT/'configs/frozen_manifest.json').read_text());check_frozen(manifest)
    cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    start=time.monotonic();queue=jobs(cfg);records=[];stop=False
    def request_stop(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,request_stop);signal.signal(signal.SIGINT,request_stop)
    C.atomic_json(ROOT/'reports/queue.json',queue)
    def status(state,active=None,pid=None):
        C.atomic_json(ROOT/'reports/status.json',{'state':state,'runner_pid':os.getpid(),
            'active_job':active,'child_pid':pid,'jobs_total':len(queue),
            'records':records,'elapsed_seconds':time.monotonic()-start,
            'updated_unix':time.time(),'protocol_sha256':manifest['sha256']['configs/protocol.json']})
    for job in queue:
        if stop or (ROOT/'STOP').exists() or time.monotonic()-start>cfg['maximum_suite_hours']*3600:
            status('interrupted');return
        check_frozen(manifest)
        dest=ROOT/job['out'];complete=dest/'complete.json'
        if complete.exists() and json.loads(complete.read_text()).get('complete'):
            records.append({'job':job['name'],'state':'already_complete'});continue
        missing=[d for d in job['deps'] if not (ROOT/d/'complete.json').exists()]
        if missing:
            records.append({'job':job['name'],'state':'blocked_dependency','dependencies':missing});status('running');continue
        if dest.exists() and any(dest.iterdir()):
            records.append({'job':job['name'],'state':'existing_incomplete_requires_review'});status('running');continue
        free=shutil.disk_usage(ROOT).free/2**30
        if free<cfg['minimum_free_disk_gib']:
            status('disk_reserve_stop',active=job['name']);return
        dest.mkdir(parents=True,exist_ok=True)
        dep_hash={}
        for dep in job['deps']:
            for name in ['complete.json','latest.pt']:
                f=ROOT/dep/name
                if f.exists():dep_hash[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
        C.atomic_json(dest/'launch.json',{'command':job['cmd'],'code_manifest':manifest,
                       'started_unix':time.time(),'free_disk_gib':free,'dependency_sha256':dep_hash})
        with (dest/'process.log').open('a') as log:
            process=subprocess.Popen(job['cmd'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                     start_new_session=True,env={**os.environ,'PYTHONUNBUFFERED':'1'})
            t0=time.monotonic();status('running',job['name'],process.pid)
            reason=None
            while process.poll() is None:
                if stop or (ROOT/'STOP').exists():reason='requested_stop'
                elif time.monotonic()-t0>job['timeout']:reason='job_timeout'
                elif time.monotonic()-start>cfg['maximum_suite_hours']*3600:reason='suite_time_limit'
                elif shutil.disk_usage(ROOT).free/2**30<cfg['minimum_free_disk_gib']:reason='disk_reserve'
                if reason:
                    os.killpg(process.pid,signal.SIGTERM)
                    try:process.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid,signal.SIGKILL);process.wait()
                    break
                status('running',job['name'],process.pid);time.sleep(15)
            ok=process.returncode==0 and complete.exists() and json.loads(complete.read_text()).get('complete')
            record={'job':job['name'],'state':'complete' if ok else 'failed','returncode':process.returncode,
                    'wall_seconds':time.monotonic()-t0,'stop_reason':reason}
            records.append(record);C.atomic_json(dest/'process_result.json',record);status('running')
            if reason:status('interrupted');return
    failures=[r for r in records if r['state'] not in ['complete','already_complete']]
    status('summarizing')
    try:
        subprocess.run([PY,'scripts/summarize.py'],cwd=ROOT,check=True)
    except subprocess.CalledProcessError:
        status('summary_failed_requires_review')
        raise
    status('complete' if not failures else 'complete_with_failures')


if __name__=='__main__':main()
