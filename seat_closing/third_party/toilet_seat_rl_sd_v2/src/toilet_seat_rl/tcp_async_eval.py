"""Out-of-process development evaluation for TCP training runs (teacher PPO/DAgger, depth-student DAgger/PPO).

Invariant: the trainer never waits for evaluation. At each evaluation point it atomically writes the checkpoint it would
have evaluated to <run>/eval_queue/it_XXXXXX.pt; this process (python -m toilet_seat_rl.tcp_async_eval <run>) evaluates
queued checkpoints in iteration order with the same evaluator, environment kwargs, cohort size and seeds as the
in-process evaluation, appends {iteration, eval, best} to <run>/eval.jsonl and owns <run>/best.pt (the queued checkpoint
with its eval field replaced) under the trainer's selection key. Teacher evaluations fork and seed the torch/numpy RNG
with the evaluation seed, as tcp_ppo does. Validation cohorts only: development evidence, never qualification.
"""
import json,os,signal,subprocess,sys,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch
from toilet_seat_rl.env import ROOT
from toilet_seat_rl.checkpoints import atomic_save

QUEUE='eval_queue'


class AsyncEvaluator:
    """Trainer-side handle: spec file, evaluator process, queue names, completion."""
    def __init__(self,run,spec):
        self.run=Path(run);self.queue=self.run/QUEUE;self.queue.mkdir()
        torch.save(dict(spec,trainer_pid=os.getpid()),self.run/'eval_spec.pt')
        self.log=(self.run/'async_eval.log').open('w')
        self.proc=subprocess.Popen([sys.executable,'-m','toilet_seat_rl.tcp_async_eval',str(self.run)],cwd=ROOT,
                                   stdout=self.log,stderr=subprocess.STDOUT)
    def name(self,iteration):
        self.check();return f'{QUEUE}/it_{int(iteration):06d}.pt'
    def check(self):
        code=self.proc.poll()
        if code is not None:raise RuntimeError(f'Async evaluator exited with {code}; see {self.run/"async_eval.log"}')
    def finish(self,timeout=None):
        """Mark the queue complete and wait for the evaluator. An evaluator error (exit code > 0) raises; a signal stop
        (negative code, e.g. the run's systemd unit being stopped) does not, so the trainer still records 'interrupted'."""
        (self.queue/'DONE').touch()
        try:code=self.proc.wait(timeout)
        finally:self.log.close()
        if code>0:raise RuntimeError(f'Async evaluator exited with {code}; see {self.run/"async_eval.log"}')
        return code


def drain(run,evaluate,key,trainer_alive,poll=2.,reference=None):
    """Evaluate queued checkpoints oldest first until the trainer is done and the queue is empty; returns rows written."""
    run=Path(run);queue=run/QUEUE;best=None;rows=0
    with (run/'eval.jsonl').open('a',buffering=1) as out:
        def emit(row):
            line=json.dumps(row,allow_nan=False);out.write(line+'\n');print(line,flush=True)
        if reference is not None:emit(dict(iteration=0,teacher_eval=reference()))
        while True:
            items=sorted(queue.glob('it_*.pt'))
            if not items:
                if (queue/'DONE').exists() or not trainer_alive():
                    if not sorted(queue.glob('it_*.pt')):break   # the last item lands before DONE / exit
                    continue
                time.sleep(poll);continue
            path=items[0];ck=torch.load(path,map_location='cpu',weights_only=False);began=time.monotonic()
            result=evaluate(ck);k=key(result);improved=best is None or k>best
            if improved:
                best=k;ck['eval']=result
                if isinstance(ck.get('ppo'),dict):ck['ppo']['eval']=result
                atomic_save(ck,run/'best.pt')
            emit(dict(iteration=int(path.stem.split('_')[1]),steps=ck.get('steps',ck.get('step')),eval=result,best=improved,
                      eval_seconds=time.monotonic()-began))
            path.unlink();rows+=1
    return rows


def _alive(pid):
    try:os.kill(int(pid),0);return True
    except OSError:return False


def _teacher(ck,device):
    from toilet_seat_rl.tcp_ppo import Agent
    agent=Agent(int(ck['observation_dim']),int(ck['action_dim']),hidden=int(ck['args'].get('hidden',256)),
                norm_obs=bool(ck['args'].get('norm_obs',True))).to(device)
    agent.load_state_dict(ck['agent']);agent.eval();agent.requires_grad_(False);return agent


def _environment(spec):
    if spec['kind']=='student':
        from toilet_seat_rl.tcp_student import camera_env
        return camera_env(int(spec['num_eval_envs']),spec['env_kwargs'],spec['adapter'],spec['model'],
                          fast_kinematics=bool(spec.get('fast_kinematics')))
    import gymnasium as gym
    from toilet_seat_rl.tcp_env import TCPActionWrapper
    env=TCPActionWrapper(gym.make('StallSeatTCP-v0',num_envs=int(spec['num_eval_envs']),obs_mode='state',sim_backend='physx_cuda',
                                  control_mode='pd_joint_delta_pos',render_mode=None,**spec['env_kwargs']),**spec['adapter'])
    if spec.get('fast_kinematics'):
        from toilet_seat_rl.tcp_fast_kinematics import install
        install(env)
    return env


def main(run):
    signal.signal(signal.SIGINT,signal.SIG_DFL)   # Ctrl+C stops like SIGTERM (negative exit code), not as an error
    run=Path(run);spec=torch.load(run/'eval_spec.pt',weights_only=False)
    torch.set_num_threads(int(spec.get('threads',2)));device=torch.device(spec.get('device','cuda'))
    env=_environment(spec);seed=int(spec['seed']);reference=None
    try:
        if spec['kind']=='student':
            from toilet_seat_rl.tcp_student import evaluate_policy,load_teacher,load_tcp_student,selection_key as key
            def evaluate(ck):return evaluate_policy(load_tcp_student(ck,device),env,seed,student=True)
            if spec.get('teacher_reference'):
                reference=lambda:evaluate_policy(load_teacher(spec['teacher_reference'],device)[0],env,seed)
        else:
            from toilet_seat_rl.tcp_ppo import _selection_key as key,evaluate as evaluate_teacher
            args=SimpleNamespace(eval_seed=seed,horizon_steps=int(spec['horizon_steps']),control_freq=float(spec['control_freq']))
            devices=[device.index if device.index is not None else torch.cuda.current_device()] if device.type=='cuda' else []
            def evaluate(ck):
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed);np.random.seed(seed)
                    return evaluate_teacher(_teacher(ck,device),env,args)
        drain(run,evaluate,key,lambda:_alive(spec['trainer_pid']),reference=reference)
    finally:
        env.close()


if __name__=='__main__':
    main(sys.argv[1])
