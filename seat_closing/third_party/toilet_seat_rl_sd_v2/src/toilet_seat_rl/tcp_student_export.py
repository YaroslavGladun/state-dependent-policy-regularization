"""Simulator-independent recurrent depth actor and explicit TCP adapter package.

Export is an artifact conversion, not a qualification or a robot deployment.
The actor has only four inputs: encoded depth history, robot proprio23, the
previous executed TCP policy command, and recurrent hidden state.
"""
import hashlib
import copy
import io
import json
from pathlib import Path
import shutil

import hydra
import torch
from omegaconf import DictConfig

from toilet_seat_rl.env import ROOT
from toilet_seat_rl.tcp_student import KIND, action_contract, load_tcp_student
from distill_vision import parse_bands


class DepthActor(torch.nn.Module):
    def __init__(self, student):
        super().__init__(); self.student = student

    def forward(self, depth_history, robot_proprio, prev_action, hidden):
        action, _, hidden_next = self.student.step(depth_history, robot_proprio, prev_action, hidden)
        return action.clamp(-1, 1), hidden_next


def trace_actor(student, spec):
    actor = DepthActor(copy.deepcopy(student).cpu()).eval()
    actor.student.aux = None  # Auxiliary prediction is a training loss only.
    example = (torch.randint(0, 256, (2, 12, int(spec['img_h']), int(spec['img_w'])), dtype=torch.uint8),
               torch.randn(2, 23), torch.randn(2, student.act_dim), torch.randn(2, student.hidden))
    with torch.no_grad(): traced = torch.jit.trace(actor, example)
    return traced, actor


def export_checkpoint(checkpoint, output):
    path = Path(checkpoint); raw = path.read_bytes(); digest = hashlib.sha256(raw).hexdigest()
    ck = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=False)
    if ck.get('kind') != KIND: raise ValueError(f'Expected {KIND}')
    action_dim, _ = action_contract(ck); spec = ck['model']
    adapter = dict(ck['metadata']['effective_adapter'])
    if action_dim != (7 if adapter.get('nullspace_action', False) else 6):
        raise ValueError('Recorded effective adapter disagrees with student action dimension')
    student = load_tcp_student(ck); traced, actor = trace_actor(student, spec)
    out = Path(output)
    if out.exists(): raise ValueError(f'{out} exists; choose a fresh export directory')
    out.mkdir(parents=True)
    traced.save(str(out/'policy.ts')); restored = torch.jit.load(str(out/'policy.ts')).eval()
    errors = {}
    with torch.no_grad():
        for n in (1, 3):
            inputs = (torch.randint(0, 256, (n, 12, int(spec['img_h']), int(spec['img_w'])), dtype=torch.uint8),
                      torch.randn(n, 23), torch.zeros(n, action_dim), torch.randn(n, student.hidden))
            action, hidden = restored(*inputs); reference, reference_hidden = actor(*inputs)
            if action.shape != (n, action_dim) or hidden.shape != (n, student.hidden):
                raise AssertionError('Export changed action or recurrent state shape')
            if not torch.isfinite(action).all() or not torch.isfinite(hidden).all() or (action.abs() > 1).any():
                raise AssertionError('Export returned an invalid command/state')
            torch.testing.assert_close(action, reference, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(hidden, reference_hidden, atol=1e-6, rtol=1e-5)
            errors[str(n)] = dict(action=float((action-reference).abs().max()), hidden=float((hidden-reference_hidden).abs().max()))
    shutil.copy2(ROOT/'src/toilet_seat_rl/preprocessing.py', out/'preprocessing.py')
    shutil.copy2(ROOT/'assets/jinx2_arm/jinx2_arm.urdf', out/'robot_kinematics.urdf')
    # Portable, simulation-independent adapter modules. Instantiate with the
    # exported URDF path explicitly; no environment or hidden gain is required.
    package = out/'toilet_seat_rl'; package.mkdir(); (package/'__init__.py').write_text('')
    for name in ('tcp_control.py', 'tcp_nullspace.py'):
        shutil.copy2(ROOT/'src/toilet_seat_rl'/name, package/name)
    (out/'adapter_config.json').write_text(json.dumps(adapter, indent=2))
    metadata = dict(kind=KIND, checkpoint_sha256=digest, teacher_sha256=ck['metadata']['teacher_sha256'],
        qualified_simulation_result=False, physical_robot_deployment=False,
        training_environment=ck['metadata']['env_kwargs'], recorded_development_evaluation=ck.get('eval'),
        training_auxiliary=dict(dim=int(spec.get('aux_dim', 0)),
            fields=(ck.get('aux_spec') or {}).get('fields', []), exported_head=False,
            semantics='Optional geometry targets supervise training only; no target values or auxiliary predictions are actor inputs'),
        action_dim=action_dim, adapter=adapter, export_parity_max_abs_errors=errors,
        input=dict(depth_history=dict(shape=['N', 12, spec['img_h'], spec['img_w']], dtype='uint8',
                   bands=parse_bands(spec['bands']), order='current6, previous6; repeat current on reset',
                   meaning='two pseudo-colour depth bands per frame, no RGB; preprocessing.encode_depth_m',
                   raw_depth='aligned depth metres, zero means missing; no synthetic noise at deployment'),
                   robot_proprio=dict(shape=['N', 23], dtype='float32', order=[
                       'qpos7 radians', 'qvel7 timestamped finite differences; zero on reset',
                       'FK blade_tip position3 in robot base metres', 'FK blade_tip rotation first two columns, row-major6'],
                       excluded=['seat angle', 'seat geometry', 'base world pose', 'contact force', 'hinge mode', 'RGB']),
                   prev_action=dict(shape=['N', action_dim], dtype='float32',
                       meaning='previous clipped TCP policy-space command actually sent to the adapter; zero on reset'),
                   hidden=dict(shape=['N', spec['hidden']], dtype='float32', meaning='previous hidden_next; zero on reset')),
        output=dict(action=dict(shape=['N', action_dim], range=[-1., 1.],
                    meaning='robot-base translation3 + rotation-vector3'+(' + signed nullspace scalar' if action_dim == 7 else '')),
                    hidden_next=['N', spec['hidden']]),
        control=dict(hz=15, joint_order=[f'joint{i}' for i in range(1, 8)],
            adapter_class='TCPNullspaceActionAdapter' if action_dim == 7 else 'TCPActionAdapter',
            adapter_usage='Remove nullspace_action from adapter_config; instantiate selected class with urdf_path=robot_kinematics.urdf, device and remaining settings. delta_action(measured_q7, actor_action) returns existing normalized joint commands.',
            controller='Retain the existing streaming controller, joint/TCP bounds and guard behavior; exported policy does not send robot commands'),
        camera=dict(width=640, height=480, fx=604.713, fy=604.787, cx=325.293, cy=244.753),
        memory='Advance once per control step; reset depth history, previous action and hidden together on every episode start.',
        qualification='Development evaluation may include contact starts and a restricted task domain. Export does not certify full-task success.')
    metadata['artifact_sha256'] = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in out.rglob('*') if p.is_file()}
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2))
    return out/'policy.ts'


@hydra.main(version_base='1.3', config_path='../../configs', config_name='tcp_student_export')
def main(cfg: DictConfig):
    if not cfg.checkpoint: raise ValueError('checkpoint=... is required')
    torch.set_num_threads(int(cfg.threads))
    print(export_checkpoint(cfg.checkpoint, ROOT/'outputs/export'/str(cfg.name)))


if __name__ == '__main__': main()
