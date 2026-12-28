"""Finite-horizon success objective with telescoping (gamma=1) shaping."""
import torch


def probability_transition(potential, previous, success, failure, timeout, *,
                           action=None, previous_action=None, blade_force=None, force_limit=20.):
    failed = failure | (timeout & ~success)
    ended = success | failed
    next_potential = torch.where(ended, torch.zeros_like(potential), potential)
    outcome = success.float() - failed.float()
    outcome = torch.where(failed, -torch.ones_like(outcome), outcome)
    cost = torch.full_like(potential, 1e-5)
    if action is not None:
        cost = cost + 1e-6 * (action.clamp(-1,1)-previous_action).square().sum(-1)
    if blade_force is not None:
        cost = cost + 1e-6 * ((blade_force-force_limit)/force_limit).clamp(0,10)
    return outcome + next_potential - previous - cost, next_potential
