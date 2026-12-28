"""Optional slew-constrained directional IK for the first free-fall retreat steps.

The nominal TCP cap and joint/slew bounds are retained. This solves the bounded
problem directly; clipping a previously solved pose-IK command can reverse the
desired translation. It is privileged expert machinery, not an actor or proof
of collision-free motion. The real streaming controller and guards still run.
"""
import torch


@torch.no_grad()
def bounded_directional_action(jacobian, translation, rotation, previous, fallback,
                               *, lower_action=None, upper_action=None,
                               joint_delta=.05, max_action=.9, slew=.6,
                               nominal_tip_step=.01, rotation_scale=.08,
                               rotation_weight=.4, preference_weight=.001,
                               iterations=80, rho=1.):
    """Batched convex local-IK solve using ADMM and a final feasible line search.

    ``jacobian`` and target translation/rotation share one coordinate frame.
    Targets are nominal per-command deltas; physical lag is not removed.
    Fallback is returned unchanged if this bounded solve cannot certify its own
    linearized limits. Downstream exact geometry and streaming guards remain
    authoritative. No source limiter or physical guard threshold is altered.
    """
    if min(joint_delta, max_action, slew, nominal_tip_step, rotation_scale, rho) <= 0:
        raise ValueError('Positive action, speed, slew and optimizer scales required')
    if rotation_weight < 0 or preference_weight <= 0 or iterations < 1:
        raise ValueError('Invalid optimization weights or iteration count')
    if jacobian.ndim != 3 or jacobian.shape[1:] != (6, 7):
        raise ValueError('Expected batched [N,6,7] arm Jacobian')
    lo = (previous-slew).clamp(min=-max_action)
    hi = (previous+slew).clamp(max=max_action)
    if lower_action is not None:
        lo = torch.maximum(lo, lower_action)
    if upper_action is not None:
        hi = torch.minimum(hi, upper_action)
    valid_bounds = (lo <= hi).all(-1)
    # Ill-posed rows are never accepted; stable temporary bounds keep the batch
    # computation finite while preserving the original action as fallback.
    lo = torch.where(valid_bounds[:, None], lo, torch.zeros_like(lo))
    hi = torch.where(valid_bounds[:, None], hi, torch.zeros_like(hi))
    clamp = lambda x: torch.minimum(torch.maximum(x, lo), hi)
    C = jacobian[:, :3] * (joint_delta/nominal_tip_step)
    W = jacobian[:, 3:] * (joint_delta/rotation_scale)
    target = translation/nominal_tip_step
    angular = rotation/rotation_scale
    ct, wt = C.transpose(1, 2), W.transpose(1, 2)
    eye = torch.eye(7, device=jacobian.device, dtype=jacobian.dtype).expand(len(jacobian), -1, -1)
    hessian = ct@C + rotation_weight*(wt@W) + preference_weight*eye
    linear = (ct@target[..., None] + rotation_weight*(wt@angular[..., None]))[..., 0] + preference_weight*fallback
    factor = torch.linalg.cholesky(hessian + rho*(eye + ct@C))
    z = clamp(fallback)
    v = (C@z[..., None])[..., 0]
    v = v/v.norm(dim=-1, keepdim=True).clamp_min(1.)
    dual_box, dual_speed = torch.zeros_like(z), torch.zeros_like(v)
    for _ in range(iterations):
        rhs = linear + rho*(z-dual_box) + rho*(ct@(v-dual_speed)[..., None])[..., 0]
        action = torch.cholesky_solve(rhs[..., None], factor)[..., 0]
        command = (C@action[..., None])[..., 0]
        z = clamp(action+dual_box)
        projected = command+dual_speed
        v = projected/projected.norm(dim=-1, keepdim=True).clamp_min(1.)
        dual_box += action-z
        dual_speed += command-v
    # Clamping ensures exact box feasibility. A convex interpolation from the
    # closest-to-zero box point corrects any remaining nominal speed excess.
    anchor = clamp(torch.zeros_like(z))
    va = (C@anchor[..., None])[..., 0]
    vz = (C@z[..., None])[..., 0]
    anchor_ok = va.norm(dim=-1) <= 1.
    direction = vz-va
    aa = direction.square().sum(-1)
    bb = 2*(va*direction).sum(-1)
    cc = va.square().sum(-1)-1.
    alpha = ((-bb+(bb.square()-4*aa*cc).clamp_min(0).sqrt())/(2*aa).clamp_min(1e-12)).clamp(0, 1)
    needs = vz.norm(dim=-1) > 1.
    alpha = torch.where(needs, alpha*(1-1e-6), torch.ones_like(alpha))
    result = anchor + alpha[:, None]*(z-anchor)
    speed = (C@result[..., None])[..., 0].norm(dim=-1)
    finite = torch.isfinite(result).all(-1)
    accepted = valid_bounds & finite & (speed <= 1+1e-6) & (~needs | anchor_ok)
    return torch.where(accepted[:, None], result, fallback), dict(
        accepted=accepted, nominal_tip_step=speed*nominal_tip_step,
        primal_box_residual=(action-z).abs().amax(-1),
        primal_speed_residual=(command-v).norm(dim=-1))
