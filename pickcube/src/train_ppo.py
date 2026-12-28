"""State PPO, initialized from distilled DiT or from scratch.

PPO clipping / networks follow ManiSkill's Apache-2.0 baseline; see vendor/.
Timeouts bootstrap from final_observation, while GAE never crosses reset.
"""
import argparse
import copy
import time
from pathlib import Path
import torch
import common as C


def gae(rewards, values, next_values, dones, gamma=.8, lam=.9):
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] - values[t]
        carry = delta + gamma * lam * (~dones[t]).float() * carry
        advantages[t] = carry
    return advantages, advantages + values


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--steps', type=int, default=5120000)
    p.add_argument('--envs', type=int, default=512)
    p.add_argument('--rollout', type=int, default=50)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatches', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--init'); p.add_argument('--anchor', type=float, default=0)
    p.add_argument('--eval-every', type=int, default=25)
    a = p.parse_args(); C.setup(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (out/'complete.json').exists(): raise RuntimeError('Refusing to overwrite completed run')
    C.atomic_json(out/'config.json', vars(a))
    log = C.Logger(out/'metrics.jsonl')
    env = C.make_env(a.envs); ev = C.make_env(64)
    net = C.StateAgent().to(C.DEVICE)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=C.DEVICE, weights_only=False)['model'])
    # Same exploration initialization and fresh critic across all PPO ablations.
    net.logstd.data.fill_(-.5)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(a.seed + 181)
        net.critic.load_state_dict(C.mlp(C.STATE_DIM, 1, 1.).to(C.DEVICE).state_dict())
    anchor = copy.deepcopy(net.actor).eval()
    for w in anchor.parameters(): w.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    obs, _ = env.reset(seed=10000 + a.seed)
    batch = a.envs * a.rollout
    assert a.steps % batch == 0 and batch % a.minibatches == 0
    iterations = a.steps // batch; mb = batch // a.minibatches
    shape = (a.rollout, a.envs)
    os = torch.zeros((*shape, C.STATE_DIM), device=C.DEVICE)
    acts = torch.zeros((*shape, C.ACTION_DIM), device=C.DEVICE)
    oldlp = torch.zeros(shape, device=C.DEVICE)
    rewards, values, nextvalues = (torch.zeros(shape, device=C.DEVICE) for _ in range(3))
    dones = torch.zeros(shape, device=C.DEVICE, dtype=torch.bool)
    start = time.monotonic()
    initial = C.evaluate_state(net, ev)
    log.log(iteration=0, env_steps=0, stage='development', **initial)
    train_success = []
    for it in range(1, iterations + 1):
        net.train()
        for t in range(a.rollout):
            os[t] = obs
            with torch.no_grad():
                act, lp, ent, val = net.sample(obs)
                acts[t], oldlp[t], values[t] = act, lp, val
            obs, rew, term, trunc, info = env.step(act.clamp(-1, 1))
            rewards[t] = rew
            done = term | trunc; dones[t] = done
            with torch.no_grad():
                boot = net.critic(obs).flatten()
                if 'final_observation' in info:
                    final_v = net.critic(info['final_observation']).flatten()
                    boot = torch.where(done, final_v, boot)
                    train_success.append(info['final_info']['episode']['success_once'][done].float().mean().item())
                nextvalues[t] = boot * (~term).float()
        with torch.no_grad(): adv, returns = gae(rewards, values, nextvalues, dones)
        bo, ba, blp, badv, br = os.flatten(0,1), acts.flatten(0,1), oldlp.flatten(), adv.flatten(), returns.flatten()
        with torch.no_grad():
            ba_ref = anchor(bo)
            # Anchor only pre-grasp approach, outside a 4 cm contact neighbourhood.
            gate = ((bo[:, 18] < .5) & (bo[:, 36:39].norm(dim=-1) > .04)).float()
        losses, kls, anchor_losses = [], [], []
        updates = 0
        kl_stopped = False
        observed_kl_max = 0.
        for epoch in range(a.epochs):
            indices = torch.randperm(batch, device=C.DEVICE)
            for j in range(0, batch, mb):
                idx = indices[j:j+mb]
                _, lp, entropy, v = net.sample(bo[idx], ba[idx])
                lr = lp - blp[idx]; ratio = lr.exp()
                # Stop BEFORE another optimizer step as soon as the sampled KL
                # exceeds the bound. Checking only after a whole epoch allowed
                # several destructive updates in the auxiliary long pilot.
                kl = ((ratio - 1) - lr).mean().detach()
                kl_value = kl.item()
                observed_kl_max = max(observed_kl_max, kl_value)
                if kl_value > .1:
                    kl_stopped = True
                    break
                ad = badv[idx]; ad = (ad - ad.mean()) / (ad.std(unbiased=False) + 1e-8)
                policy_loss = torch.max(-ad * ratio, -ad * ratio.clamp(.8,1.2)).mean()
                value_loss = .5 * (v - br[idx]).square().mean()
                aloss = ((net.actor(bo[idx]) - ba_ref[idx]).square().mean(-1) * gate[idx]).mean()
                loss = policy_loss + .5 * value_loss + a.anchor * aloss
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), .5); opt.step()
                losses.append(loss.detach()); kls.append(kl); anchor_losses.append(aloss.detach())
                updates += 1
            if kl_stopped: break
        if it % 5 == 0 or it == 1:
            log.log(iteration=it, env_steps=it*batch, stage='train',
                    success_once=sum(train_success)/max(len(train_success),1),
                    loss=torch.stack(losses).mean().item(), kl=torch.stack(kls).mean().item(),
                    anchor_mse=torch.stack(anchor_losses).mean().item(), updates=updates, kl_early_stop=kl_stopped,
                    max_observed_kl=observed_kl_max,
                    steps_per_second=it*batch/(time.monotonic()-start))
            train_success.clear()
        if it % a.eval_every == 0 or it == iterations or C.STOP:
            result = C.evaluate_state(net, ev)
            log.log(iteration=it, env_steps=it*batch, stage='development', **result)
            C.atomic_save(out/'latest.pt', {'model':net.state_dict(),'optimizer':opt.state_dict(),
                           'iteration':it,'env_steps':it*batch,'config':vars(a), 'kind':'state',
                           'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state()})
        if C.STOP: break
    complete = it == iterations and not C.STOP
    C.atomic_json(out/('complete.json' if complete else 'interrupted.json'),
                  {'complete':complete,'env_steps':it*batch,'development':result,
                   'wall_seconds':time.monotonic()-start})
    env.close(); ev.close()


if __name__ == '__main__': main()
