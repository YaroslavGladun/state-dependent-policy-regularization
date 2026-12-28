import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import torch
import common as C
from train_ppo import gae
from models import DepthDiT, DepthPolicy


class NumericalTests(unittest.TestCase):
    def test_timeout_bootstrap_and_episode_boundary(self):
        r=torch.tensor([[1.],[2.],[3.]]);v=torch.zeros_like(r)
        nv=torch.tensor([[10.],[20.],[30.]]);done=torch.tensor([[False],[True],[False]])
        a,ret=gae(r,v,nv,done,1.,1.)
        torch.testing.assert_close(a,torch.tensor([[33.],[22.],[33.]]))

    def test_visual_input_excludes_privileged_fields(self):
        o={'agent':{'qpos':torch.randn(2,9),'qvel':torch.randn(2,9)},
           'extra':{'tcp_pose':torch.randn(2,7),'goal_pos':torch.randn(2,3),'is_grasped':torch.ones(2),
                    'obj_pose':torch.randn(2,7)},
           'sensor_data':{'base_camera':{'depth':torch.ones(2,64,64,1,dtype=torch.int16)*500}}}
        d,p=C.visual_inputs(o);o['extra']['is_grasped'].zero_();o['extra']['obj_pose'].fill_(1000)
        dd,pp=C.visual_inputs(o);torch.testing.assert_close(p,pp);torch.testing.assert_close(d,dd)
        self.assertEqual(p.shape,(2,28))

    def test_depth_units_and_invalid_pixels(self):
        d=torch.tensor([200,1100,2000,0],dtype=torch.int16)
        torch.testing.assert_close(C.depth_float(d),torch.tensor([0.,.5,1.,1.]))

    def test_dit_train_and_sample_finite(self):
        C.setup(998);m=DepthDiT().cuda();d=torch.randint(200,2000,(4,1,C.IMAGE_SIZE,C.IMAGE_SIZE),device='cuda',dtype=torch.int16)
        p=torch.randn(4,28,device='cuda');a=torch.rand(4,8,4,device='cuda')*2-1
        loss=m.loss(d,p,a);loss.backward();self.assertTrue(torch.isfinite(loss))
        self.assertGreater(m.out.weight.grad.abs().sum().item(),0)
        g=torch.Generator(device='cuda').manual_seed(5);out=m.sample(d,p,g)
        self.assertEqual(out.shape,(4,8,4));self.assertTrue(torch.isfinite(out).all());self.assertLessEqual(out.abs().max(),1.)


class SimulatorTests(unittest.TestCase):
    @torch.no_grad()
    def test_grasp_reset_after_real_contacts_and_autoreset(self):
        C.setup(991)
        expert = C.load_state(C.ROOT/'runs/source_expert_selected/latest.pt')
        for visual in [False, True]:
            with self.subTest(visual=visual):
                env = C.make_env(8, visual=visual)
                try:
                    obs, _ = env.reset(seed=100000)
                    for _ in range(49):
                        obs, *_ = env.step(expert.act(C.state_from_env(env)))
                    late = C.state_from_env(env)
                    self.assertTrue(late[:, 18].bool().any())
                    # Partial reset must leave ongoing environments untouched.
                    obs, info = env.reset(seed=100001, options={'env_idx': torch.arange(4, device='cuda')})
                    partial = C.state_from_env(env)
                    self.assertTrue((partial[:4, 18] == 0).all())
                    torch.testing.assert_close(partial[4:, 18], late[4:, 18])
                    self.assertTrue((info['is_grasped'][:4] == 0).all())
                    if visual:
                        torch.testing.assert_close(obs['extra']['is_grasped'].float(), partial[:, 18])
                    else:
                        torch.testing.assert_close(obs, partial)
                    # Explicit reset has physically open, separated fingers.
                    obs, _ = env.reset(seed=100001)
                    initial = C.state_from_env(env)
                    self.assertTrue((initial[:, 18] == 0).all())
                    self.assertTrue((initial[:, 7:9] > .039).all())
                    self.assertTrue((torch.linalg.vector_norm(initial[:, 36:39], dim=-1) > .1).all())
                    # The observation transform itself must leave physical state
                    # and every non-grasp component exactly unchanged.
                    raw = env.unwrapped.get_obs()
                    qpos = env.unwrapped.agent.robot.get_qpos().clone()
                    fixed = env._env.observation(raw)
                    torch.testing.assert_close(qpos, env.unwrapped.agent.robot.get_qpos(), rtol=0, atol=0)
                    if visual:
                        rd, rp = C.visual_inputs(raw); fd, fp = C.visual_inputs(fixed)
                        torch.testing.assert_close(rd, fd, rtol=0, atol=0)
                        torch.testing.assert_close(rp, fp, rtol=0, atol=0)
                    else:
                        keep = torch.arange(C.STATE_DIM, device='cuda') != 18
                        torch.testing.assert_close(raw[:, keep], fixed[:, keep], rtol=0, atol=0)
                    for _ in range(50):
                        obs, _, _, trunc, info = env.step(expert.act(C.state_from_env(env)))
                    self.assertTrue(trunc.all())
                    self.assertTrue((env.unwrapped.elapsed_steps == 0).all())
                    self.assertTrue((C.state_from_env(env)[:, 18] == 0).all())
                    final = info['final_observation']
                    current_grasp = obs['extra']['is_grasped'] if visual else obs[:, 18]
                    final_grasp = final['extra']['is_grasped'] if visual else final[:, 18]
                    self.assertTrue((current_grasp == 0).all())
                    self.assertTrue(final_grasp.bool().any())
                    torch.testing.assert_close(final_grasp.bool(), info['final_info']['is_grasped'])
                finally:
                    env.close()

    def test_state_schema_and_paired_initial_states(self):
        C.setup(997);es=C.make_env(8);ed=C.make_env(8,visual=True)
        s,_=es.reset(seed=123321);d,_=ed.reset(seed=123321)
        torch.testing.assert_close(s,C.state_from_env(es))
        torch.testing.assert_close(s,C.state_from_env(ed),rtol=0,atol=1e-6)
        # Rendering/non-rendering goal transforms differ by sub-micrometre
        # floating-point roundoff. Pairing uses declared numerical tolerance.
        self.assertLessEqual((s-C.state_from_env(ed)).abs().max().item(),1e-5)
        for _ in range(3):
            s,_,_,_,_=es.step(torch.zeros((8,4),device='cuda'))
            torch.testing.assert_close(s,C.state_from_env(es))
        es.close();ed.close()


if __name__=='__main__':unittest.main()
