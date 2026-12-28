"""StallSeatClose-v0: MeasuredSeatRelease-v0 over many stalls, with a firmly held hinge in a share of episodes.

Invariant: the robot, controller, sensors, observation layout (88/96), success, failure and the free-seat physics are
MeasuredSeatRelease-v0's. Each env row gets one stall at scene build (a seeded, balanced permutation of `stalls`; the
measured stall comes from assets/scene, the rest from assets/stalls) and its start pose is rejection-sampled against
that stall's own panels. Every episode draws whether the hinge is held: a held seat gets a stiffness-0 drive brake
(damping held_damping, torque limit held_torque_ratio x m*g*rho of that seat, so it stays at any angle until pushed and
the robot has to close it all the way; unloaded it creeps under 0.1 deg per episode); a free seat keeps the benchmark joint
friction and damping. The held flag is never observed: a policy has to tell the modes apart from how the seat moves.
The horizon is HORIZON = 900 steps (60 s), not 600: under the 0.15 m/s commanded tip-speed cap, a release attempt and
then a full push of a held seat (~0.7 m of edge travel) take 40-55 s (stall_expert closes most held seats only after 40 s).
Training-only options: held seats may start part-way down; a brake ratio below 1 is a stiff hinge that falls by itself once
pushed about asin(ratio) below the balance point (a curriculum from the release toward the full push; the benchmark holds
from 1.2); and held_progress_credit pays a held timeout for the closing progress it banked (a held seat keeps every pushed
degree; the potential alone telescopes away under gamma=1). clock_switch_step appends one raw bit, elapsed steps >=
clock_switch_step, after everything else (state dims 0..95 keep their meaning): an input of the privileged state teacher
that imitates the clock-switched expert, never of the depth student, which has to count to the switch with its memory.
Hook hints (training-only reward shaping, a potential that telescopes away under gamma=1): the two ends of the blade's top
crossbar (EARS, +-32 mm across the blade at its tip) are the hooks. hook_potential_weight pulls the nearer ear toward a
point 6 mm behind the seat's top face (the face toward the wall while the seat is up), 8 mm inside its side edge, 0.30 m up
the seat, on the start's side (sd_right hooks toilet +y, sd_left -y); hooked_weight pays while an ear is behind the top face
and over the seat. hook_observations appends the ear-to-target vectors in the seat frame and the hooked bit (7 values,
before the clock). held_ratio_curriculum=(lo,hi) starts held brakes at that ratio range and moves them in
curriculum_levels equal steps (equal ratios with curriculum_geometric) to held_torque_ratio_range whenever both held and free seats succeed at least
curriculum_promote of the time in a cohort (free seats curriculum_promote_free when set: in stall_scratch_held_seed0 the
longer push cost free seats 96.5 -> 91.4%, a falling seat hitting tool_body, while held ones kept passing 70%): the first episode every env row starts at the current level, judged once all
of them have ended (so quick successes do not outnumber 900-step timeouts) (a ratio below 1 falls by
itself once pushed past asin(ratio) below balance, so early levels need only a short push). The same levels shrink a
reverse start curriculum to the benchmark start: every seat starts up to curriculum_start_drop_deg below its stop (a free
seat that starts past balance falls by itself) and held seats start part-way down (held_start_range_deg) with probability
held_start_probability, both scaled by 1 - level/curriculum_levels; a held seat that starts part-way down always gets a
brake from held_ratio_target (the benchmark range), or it would fall closed by itself. The hook potential is linear in the nearer ear's
distance to its target, zero beyond hook_radius. sweep_clear_weight (success_probability profile) costs, per step while the
seat is past balance, how deep the tool body reaches into the swing the seat still has on its way closed, counted from
SWEEP_MARGIN outside its parts (sweep_intrusion). No exact-box measure told stall_scratch_held_free_seed0's free-seat
tool_body hits from its successes (the body passes within 0-2 cm of the seat edge in both), so the cost asks for a margin.
sweep_clear_lead_deg starts that cost before balance.
contact_fail_weight (same profile) adds that much to the -1 of an episode that ends in a forbidden contact, so touching
costs more than running out of time.
free_fail_weight (same profile) adds that much to the -1 of a free seat's failure or timeout: the push before balance cannot
tell the modes apart, and on level 17 PPO traded free seats for held ones about one for one (deterministic free / held
96.5 / 67 -> 83.6 / 82%). With free_fail_target it is a Lagrange multiplier on free success, moved after every cohort
(free_fail_price), so held seats gain only where free ones do not lose; without the held curriculum (no cohorts, as in
the evaluation env) it stays put. stats_block (training, with the held curriculum) prints every that many steps how the
episodes that ended went, by hinge mode (mode_outcomes): a cohort reads a policy ~25 iterations old, and freefail_r2's free
slide showed there ~30 iterations late, which the price controller fed on.
Start from the goal (training only): hook_start_library is a stall_hook_poses file of validated hooked arm poses (stall,
side, base pose, the reset pose q_start of that base pose and the hooked pose q_hook, and which joint-space blends
q_start + alpha (q_hook - q_start) on ALPHAS are contact-free). With probability hook_start_probability a row whose stall is
in the library starts from a random entry of its stall at a valid alpha >= hook_start_alpha_low, its seat 1 deg below the
stop and its side from the entry. The alpha floor moves down the library's own grid (lib['alphas']) with the curriculum
levels: from the grid index of hook_start_alpha_low to index 0 in curriculum_levels equal index steps; half the hook
starts sit at the current floor and a level is judged on those only;
the probability stays, so at the top level hook starts cover the whole path from the benchmark start to the hook. While
the library is in use a level is judged on the cohort's hook-start episodes only (the curriculum's frontier: with the
floor at 0.7 every hooked start succeeded and every other failed, which held the pooled rate below the threshold). reset(options=dict(hook_entries=..,
hook_alpha=..)) forces every reset row onto the given entries and alpha (validation in stall_hook_poses).
staged_reward=True (with reward_profile='dense'; gamma < 1) replaces the reward by the seat-up recipe of ../toilet_seat_rl
(main), turned to closing: every step pays, up to 10 (normalised to 1). Above balance: 2 x reach (the nearer ear to its hook
target, a broad tanh(3d) plus a sharp tanh(20d) half, x (0.6 + 0.4 align); 1.5 x since the hook terms below): the blade pointing through the seat toward the
wall and HOOK_SKEW inward, as in the stall_hook_poses poses, whose tool body stays outside the seat's swing) + 0.5 x hooked + 0.5 tanh(closing torque / 2 N m)
+ 5 x sqrt(progress to 1 deg past balance) <= 7.5. Past balance: 7.5 +
sqrt(closing progress to the rim) + while not closed 0.5 x reach + the torque term (a held seat is pushed down by the hook), once closed 0.75
x retreat (to success_retreat) + 0.75 x at rest. Success 10, failure -5. Above balance hook_block_weight x (how far, up to
2 cm, an ear in front of the top face is already inside the seat edge) is paid, and hook_rounded_weight (taken from
the reach's 1.5) pays an ear that has come round the edge, behind the top face, as its own milestone: the way in goes back first, then in. Costs as there: action rate, tip speed over
tip_speed_limit, blade force over force_limit, platform clearance (self_clear_*), and fixture_clear_weight x the squared
shortfall of the smallest gap between the robot (all collision parts but the blade) and the stall's fixed nodes (walls,
bowl, fittings; their boxes) below fixture_clear_margin.

auxiliary.ReleaseTargets.from_env asserts one balance angle for all rows; for this env only it is given the median
(the stalls differ by at most 0.25 deg, below the 2 deg release margin of its target).
"""
import copy
import json
import math

import numpy as np
import torch
import trimesh
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.articulation import Articulation

import sapien
import toilet_seat_rl.auxiliary as auxiliary
from toilet_seat_rl.env import ROOT,MeasuredSeatReleaseEnv,base,sd
from toilet_seat_rl.teacher_features import LINKS,CollisionFeatures,retreat_vector

STALLS=ROOT/'assets/stalls'
MEASURED='measured'
FAR=1e3  # padding for missing seat parts: never the nearest part
HORIZON=900
EARS=((.032,.0005,-.004),(-.032,.0005,-.004))   # crossbar-end hooks in the blade_tip frame (tool_blade collision boxes)
HOOK_X,HOOK_INSET,HOOK_BEHIND=.30,.008,.006
HOOK_AROUND=.02   # the way in: an ear in front of the top face goes round the edge, via this far outside it at hook depth
HOOK_FRONT=.03    # the approach waypoint of stall_hook_poses: HOOK_AROUND outside the edge, this far in front of the top face
# Blend grid of new libraries, dense near the hook: the last tenth of the blend carries ~8 cm of the ear's way round the
# edge (behind the seat), which a 0.1 step asked in one go (stall_hook_stage1_around_seed0 never hooked from 0.8).
ALPHAS=torch.tensor([0.,.15,.3,.45,.6,.7,.8,.875,.925,.965,1.])
HOOK_SKEW=math.radians(25)   # the blade points toward the wall and this far inward, so the tool body stays outside the seat edge
SWEEP_MARGIN,SWEEP_SCALE=.02,.05   # sweep_clear: the tool body kept 2 cm outside every seat part; full cost 3 cm inside it
FREE_FAIL_STEP,FREE_FAIL_MAX=10.,4.   # free_fail_target: price change per unit of free success off target per cohort; its cap


def catalog_ids():
    return [s['id'] for s in json.loads((STALLS/'catalog.json').read_text())['stalls']]


def stall_ids(stalls):
    """'all' = measured + diverse50, 'diverse50' = the 50 reconstructions, or an explicit list."""
    if stalls=='all':return [MEASURED]+catalog_ids()
    if stalls=='diverse50':return catalog_ids()
    ids=[stalls] if isinstance(stalls,str) else list(stalls)
    unknown=set(ids)-set([MEASURED]+catalog_ids())
    if unknown or not ids:raise ValueError(f'Unknown stalls: {sorted(unknown) or ids}')
    return ids


def stall_dir(stall):
    return ROOT/'assets/scene' if stall==MEASURED else STALLS/stall


def assign_stalls(ids,num_envs,seed):
    """Row i gets ids[order[i % S]]: every stall appears floor(N/S) or ceil(N/S) times, in a physics-seeded order."""
    order=np.random.default_rng([int(seed),5711]).permutation(len(ids))
    return [ids[order[i%len(ids)]] for i in range(num_envs)]


def balanced_held(groups,generator=None):
    """Exactly half (rounded at random) of every stall group's rows held, the rest free."""
    held=torch.zeros(len(groups),dtype=torch.bool,device=groups.device)
    for g in groups.unique().tolist():
        rows=(groups==g).nonzero().flatten()
        rows=rows[torch.randperm(len(rows),generator=generator,device='cpu').to(rows.device)]
        n=len(rows)//2+int(len(rows)%2 and torch.rand((),generator=generator).item()<.5)
        held[rows[:n]]=True
    return held


def brake_torque(omega,damping,limit):
    """Torque of the stiffness-0 brake drive opposing omega: damping*omega saturated at the held torque limit."""
    return torch.maximum(torch.minimum(damping*omega,limit),-limit)


def sweep_intrusion(local,theta,parts):
    """0..1 per row: how deep corners `local` (N,K,3, seat frame) reach into the swing the seat still has on its way closed:
    ahead of its plane by a rotation below theta, at a radius from the hinge axis within a seat part's x extent and inside its
    y extent (parts (N,P,2,3): the seat-frame collision boxes, a slab ring, each widened by SWEEP_MARGIN); that lateral depth
    over SWEEP_SCALE, the deepest corner and part. Boxes are not merged, so a corner on the seam of two halves counts only the
    margin."""
    ahead=torch.atan2(-local[...,2],local[...,0])   # rotation left before the seat's plane reaches the corner
    r,y=local[...,[0,2]].norm(dim=-1)[:,:,None],local[...,1][:,:,None];lo,hi=parts[:,None,:,0],parts[:,None,:,1]
    inside=(r>lo[...,0]-SWEEP_MARGIN)&(r<hi[...,0]+SWEEP_MARGIN)&((ahead>0)&(ahead<theta[:,None]))[:,:,None]
    depth=torch.minimum(y-lo[...,1],hi[...,1]-y)+SWEEP_MARGIN
    return ((depth/SWEEP_SCALE).clamp(0,1)*inside).amax((1,2))


def cohort_starts(cohort,env_idx):
    """Reset rows whose cohort episode starts now: rows waiting (0) and rows reset again before their running episode (1)
    ended. An episode that ends is marked 2 in the same step, before any autoreset, so a reset of a running row is an
    external one: ManiSkill's own reset in __init__ followed by the trainer's, which redraws the hinge mode. Counting only
    waiting rows kept the __init__ draw's held labels, so every first cohort after env creation mixed held and free seats
    (level 20: true free ~95% / held ~28% reported as 61% / 64%)."""
    return env_idx[cohort[env_idx]<2]


def curriculum_range(start,target,f,geometric=False):
    """Held brake ratio range at curriculum fraction f in [0,1]: linear from start to target, or geometric (every level
    multiplies both bounds by the same factor, so a weak brake grows by as small a share as a strong one)."""
    (a,b),(c,d)=start,target
    return (a*(c/a)**f,b*(d/b)**f) if geometric else (a+f*(c-a),b+f*(d-b))


def free_fail_price(price,target,free):
    """Price of a free seat's failure after a cohort whose free seats succeeded `free` of the time: a Lagrange multiplier on
    free success >= target, FREE_FAIL_STEP up per unit below target and as much down above it, within [0,FREE_FAIL_MAX]."""
    return min(max(price+FREE_FAIL_STEP*(target-free),0.),FREE_FAIL_MAX)


def mode_outcomes(ended,success,fail,contact,held):
    """(2,4) counts of the episodes ending now: rows free / held, columns success, forbidden contact, other failure (the
    streaming guard), timeout (success and fail never coincide)."""
    kind=torch.stack([success,fail&contact,fail&~contact,~success&~fail],1)&ended[:,None]
    return torch.stack([(kind&~held[:,None]).sum(0),(kind&held[:,None]).sum(0)])


def hook_direction(S,side):
    """World blade direction of a hook on `side`: the seat's top-face normal (toward the wall) turned HOOK_SKEW inward."""
    return math.cos(HOOK_SKEW)*S[:,:,2]-math.sin(HOOK_SKEW)*side[:,None]*S[:,:,1]


def padded_part_bounds(metas):
    """Per-row seat-part AABBs (N,P,2,3) in the seat frame; short rows are padded with far-away boxes."""
    cache={}
    for m in metas:
        key=str(m['_dir'])
        if key not in cache:
            cache[key]=np.array([trimesh.load(m['_dir']/f,force='mesh').bounds for f in m['files']['seat_collision']])
    size=max(len(b) for b in cache.values())
    pad=lambda b:np.concatenate([b,np.tile([[[FAR]*3,[FAR+1]*3]],(size-len(b),1,1))]) if len(b)<size else b
    return np.stack([pad(cache[str(m['_dir'])]) for m in metas])


class StallStartGeometry:
    """reset_geometry.StartGeometry.valid for rows of different stalls in one pass: one FK call gives the robot's link boxes
    (identical for every stall) and each row is tested against its own stall's padded panel boxes, with the same 2 mm
    margin and the same beyond-partition test for right_panel (+y) / left_panel (-y) names."""
    def __init__(self,geometries):
        first=next(g for g in geometries if g is not None)
        self.chain,self.parts,device=first.chain,first.parts,first.parts[0][1].device
        size=max(len(g.panels) for g in geometries if g is not None)
        self.boxes=torch.full((len(geometries),size,2,3),FAR,device=device);self.boxes[...,1,:]+=1
        self.kind=torch.zeros(len(geometries),size,dtype=torch.long,device=device)
        for k,g in enumerate(geometries):
            for j,(name,b) in enumerate(g.panels if g is not None else []):
                self.boxes[k,j]=b
                self.kind[k,j]=1 if 'right_panel' in name else (-1 if 'left_panel' in name else 0)

    def link_boxes(self,p,yaw,qpos):
        fk=self.chain.forward_kinematics(qpos);lows,highs=[],[]
        c,s=yaw.cos()[:,None],yaw.sin()[:,None]
        for name,points in self.parts:
            t=fk[name].get_matrix()
            v=torch.einsum('nij,kj->nki',t[:,:3,:3],points)+t[:,None,:3,3]
            w=torch.stack([c*v[:,:,0]-s*v[:,:,1],s*v[:,:,0]+c*v[:,:,1],v[:,:,2]],-1)+p[:,None]
            lows.append(w.amin(1));highs.append(w.amax(1))
        return torch.stack(lows,1),torch.stack(highs,1)

    def valid(self,p,yaw,qpos,groups):
        lo,hi=self.link_boxes(p,yaw,qpos)
        lo,hi=lo[:,:,None],hi[:,:,None]
        b=self.boxes[groups];blo,bhi=b[:,None,:,0],b[:,None,:,1]
        overlap=((hi>blo-.002)&(lo<bhi+.002)).all(-1)
        within=(hi[...,0]>blo[...,0])&(lo[...,0]<bhi[...,0])&(hi[...,2]>blo[...,2])&(lo[...,2]<bhi[...,2])
        kind=self.kind[groups][:,None]
        beyond=torch.where(kind>0,hi[...,1]>blo[...,1]-.002,lo[...,1]<bhi[...,1]+.002)&(kind!=0)
        return ~(overlap|within&beyond).any((1,2))


class StallCollisionFeatures(CollisionFeatures):
    """teacher_features.CollisionFeatures with each row's own seat parts instead of toilet_meta[0]'s."""
    def __init__(self,env):
        self.parts={link:torch.stack([p for name,p in env._start_geometry.parts if name==link]) for link in LINKS}
        self.bounds=torch.tensor(padded_part_bounds(env.toilet_meta),dtype=torch.float32,device=env.device)

    def __call__(self,env,info):
        seat_rotation=env._seat_R(info['seat_theta']);clearances=[]
        for link,corners in self.parts.items():
            pose=env.agent.robot.links_map[link].pose
            world=torch.einsum('nij,ckj->ncki',base.quaternion_to_matrix(pose.q),corners)+pose.p[:,None,None]
            local=torch.einsum('nji,nckj->ncki',seat_rotation,world-env._hinge[:,None,None])
            lo,hi=local.amin(2),local.amax(2)
            gap=torch.maximum(self.bounds[:,None,:,0]-hi[:,:,None],lo[:,:,None]-self.bounds[:,None,:,1]).clamp(min=0)
            clearances.append(gap.norm(dim=-1).amin((1,2)))
        delta,ready=retreat_vector(env,info)
        rotation=base.quaternion_to_matrix(env.agent.robot.root.pose.q)
        delta=torch.einsum('nji,nj->ni',rotation,delta)
        return torch.cat([torch.stack(clearances,1).div(.1).clamp(0,4),delta.div(.2).clamp(-4,4),ready[:,None].float()],1)


@register_env('StallSeatClose-v0',max_episode_steps=HORIZON)
class StallSeatCloseEnv(MeasuredSeatReleaseEnv):
    NO_NORM_KEYS=MeasuredSeatReleaseEnv.NO_NORM_KEYS|{'episode_clock'}

    def __init__(self,*args,stalls='all',held_probability=.5,held_torque_ratio_range=(1.2,2.5),held_damping=1e5,
                 held_assignment='bernoulli',held_start_probability=0.,held_start_range_deg=(5.,35.),
                 closing_potential_weight=.1,grab_potential_weight=.1,force_cost_weight=0.,held_progress_credit=0.,clock_switch_step=None,
                 hook_potential_weight=0.,hooked_weight=0.,hook_observations=False,held_ratio_curriculum=None,curriculum_levels=10,
                 curriculum_promote=.5,curriculum_start_drop_deg=0.,hook_radius=.4,curriculum_geometric=False,curriculum_promote_free=None,
                 staged_reward=False,fixture_clear_weight=1.,fixture_clear_margin=.04,hook_start_library=None,
                 hook_start_probability=0.,hook_start_alpha_low=.7,hook_block_weight=0.,
                 hook_reach_weight=1.5,hook_rounded_weight=0.,sweep_clear_weight=0.,contact_fail_weight=0.,sweep_clear_lead_deg=0.,
                 free_fail_weight=0.,free_fail_target=None,stats_block=0,**kwargs):
        if clock_switch_step is not None and not 0<int(clock_switch_step)<HORIZON:raise ValueError('clock_switch_step lies inside the horizon')
        self.clock_switch_step=None if clock_switch_step is None else int(clock_switch_step)
        lo,hi=map(float,held_torque_ratio_range)
        if min(closing_potential_weight,grab_potential_weight,force_cost_weight,held_progress_credit,hook_potential_weight,hooked_weight,sweep_clear_weight,contact_fail_weight,free_fail_weight)<0:raise ValueError('Reward weights must be nonnegative')
        self.sweep_clear_weight,self.contact_fail_weight=float(sweep_clear_weight),float(contact_fail_weight)
        if free_fail_target is not None and not 0<free_fail_target<=1:raise ValueError('free_fail_target is a free success share in (0,1]')
        self.free_fail_weight,self.free_fail_target=float(free_fail_weight),None if free_fail_target is None else float(free_fail_target)
        if int(stats_block)<0:raise ValueError('stats_block counts steps (0: off)')
        self.stats_block=int(stats_block)
        if not 0<=sweep_clear_lead_deg<=15:raise ValueError('sweep_clear_lead_deg within [0,15]')
        self.sweep_clear_lead=float(sweep_clear_lead_deg)*base.DEG
        self.hook_potential_weight,self.hooked_weight,self.hook_observations=float(hook_potential_weight),float(hooked_weight),bool(hook_observations)
        if staged_reward and kwargs.get('reward_profile','dense')!='dense':raise ValueError("staged_reward replaces reward_profile='dense'")
        self.staged_reward,self.fixture_clear_weight,self.fixture_clear_margin=bool(staged_reward),float(fixture_clear_weight),float(fixture_clear_margin)
        if not 0<=hook_start_probability<=1 or not 0<=hook_start_alpha_low<=1:raise ValueError('hook start probability and alpha within [0,1]')
        if hook_start_probability>0 and not hook_start_library:raise ValueError('hook_start_probability needs hook_start_library')
        self.hook_start_library=hook_start_library
        self.hook_start_probability=self.hook_start_full=float(hook_start_probability)
        self.hook_start_alpha_low=self.hook_start_alpha_full=float(hook_start_alpha_low)
        self.hook_block_weight=float(hook_block_weight)
        if hook_reach_weight+hook_rounded_weight>1.5+1e-9:raise ValueError('reach + rounded weights exceed the 1.5 the stage budget holds')
        self.hook_reach_weight,self.hook_rounded_weight=float(hook_reach_weight),float(hook_rounded_weight)
        self.held_ratio_target=(lo,hi);self.curriculum_level=0;self.hook_radius=float(hook_radius)
        if not 0<=curriculum_start_drop_deg<=12 or self.hook_radius<=0:raise ValueError('start drop within [0,12] deg, hook_radius > 0')
        self.start_drop=self.start_drop_full=float(curriculum_start_drop_deg)*base.DEG
        if held_ratio_curriculum is not None:
            c0,c1=map(float,held_ratio_curriculum)
            if not 0<c0<=c1 or int(curriculum_levels)<1 or not 0<curriculum_promote<=1:raise ValueError('Invalid held curriculum')
            self.curriculum_start,self.curriculum_levels=(c0,c1),int(curriculum_levels)
            self.curriculum_promote=float(curriculum_promote);lo,hi=c0,c1
            self.curriculum_promote_free=self.curriculum_promote if curriculum_promote_free is None else float(curriculum_promote_free)
            if not 0<self.curriculum_promote_free<=1:raise ValueError('Invalid free-seat promotion share')
        self.held_ratio_curriculum,self.curriculum_geometric=held_ratio_curriculum,bool(curriculum_geometric)
        self.grab_potential_weight=float(grab_potential_weight)
        if held_progress_credit>=1:raise ValueError('A held timeout must stay below a success: held_progress_credit < 1')
        self.closing_potential_weight,self.force_cost_weight=float(closing_potential_weight),float(force_cost_weight)
        self.held_progress_credit=float(held_progress_credit)
        if not 0<=held_probability<=1:raise ValueError('held_probability must be within [0,1]')
        if not 0<lo<=hi:raise ValueError('held_torque_ratio_range must be positive and ordered')
        if held_assignment not in ('bernoulli','balanced'):raise ValueError('held_assignment is bernoulli or balanced')
        if held_assignment=='balanced' and held_probability!=.5:raise ValueError('balanced assignment holds exactly half')
        a,b=map(float,held_start_range_deg)
        # Above ~40 deg a lowered seat can intersect the robot's sd_right start pose, which start validation does not check.
        if not 0<=held_start_probability<=1 or not 2.5<a<=b<=40:
            raise ValueError('held_start_range_deg must lie above the closed band (2 deg) and at most 40 deg')
        self.stalls=stall_ids(stalls)
        self.held_probability,self.held_torque_ratio_range,self.held_damping=float(held_probability),(lo,hi),float(held_damping)
        self.held_assignment,self.held_start_probability=held_assignment,float(held_start_probability)
        self.held_start_full=self.held_start_probability
        self.held_start_range=(a*base.DEG,b*base.DEG)
        super().__init__(*args,**kwargs)

    def _load_scene(self,options):
        self.env_toilets=assign_stalls(self.stalls,self.num_envs,self.physics_seed)
        originals={s:json.loads((stall_dir(s)/'meta.json').read_text()) for s in sorted(set(self.env_toilets))}
        rng=np.random.default_rng(self.physics_seed)
        bodies,seats,self.toilet_meta,mu=[],[],[],[]
        for i,stall in enumerate(self.env_toilets):
            m=copy.deepcopy(originals[stall]);path=stall_dir(stall);m['_dir']=path
            if self.randomize_physics:
                mass=rng.uniform(*self.physics['mass_range'])
                ratio=mass/m['seat']['mass_kg']
                m['seat']['mass_kg']=mass
                m['seat']['inertia_at_com']=(np.array(m['seat']['inertia_at_com'])*ratio).tolist()
                m['dynamics'].update(joint_friction=float(rng.uniform(*self.physics['hinge_friction_range'])),
                                     damping=float(rng.uniform(*self.physics['hinge_damping_range'])))
            self.toilet_meta.append(m)
            b=self.scene.create_actor_builder()
            b.set_scene_idxs([i])
            b.add_nonconvex_collision_from_file(str(path/'static_collision.obj'))
            b.add_visual_from_file(str(path/'static_visual.glb'))
            b.initial_pose=sapien.Pose()
            body=b.build_static(name=f'stall_{i}')
            bodies.append(body)
            art=self._build_seat(m,i)
            seats.append(art)
            # As env.py: diffuse visual materials for the IR projector; hinge-local seat parts do not collide with the stall.
            for visual_material in self._materials(body,0)+self._materials(art.links_map['seat'],0):
                visual_material.metallic=0.
                visual_material.roughness=.8
            for shape in body._bodies[0].collision_shapes:
                groups=list(shape.get_collision_groups());groups[2]|=1<<26
                shape.set_collision_groups(groups)
            shapes=art.links_map['seat']._objs[0].collision_shapes
            assert len(shapes)==len(m['files']['seat_collision'])
            for k in m['files']['hinge_fixture_parts']:
                groups=list(shapes[k].get_collision_groups());groups[2]|=1<<26
                shapes[k].set_collision_groups(groups)
            wet=rng.random()<self.physics['wet_probability']
            friction=rng.uniform(*self.physics['wet_friction_range' if wet else 'dry_friction_range'])
            kinetic=friction*rng.uniform(*self.physics['kinetic_ratio_range'])
            restitution=float(rng.uniform(*self.physics['restitution_range']))
            if not self.randomize_physics:
                friction,kinetic,restitution=.3,.24,.02
            m['dynamics']['contact_restitution']=restitution
            m['dynamics']['wet_contact']=bool(wet and self.randomize_physics)
            # One material per row, assigned directly and referenced by the shapes (the SAPIEN 3.0.3 reuse bug).
            material=sapien.physx.PhysxMaterial(float(friction),float(kinetic),restitution)
            for obj in (self.agent.robot.links_map['tool_blade']._objs[i],art.links_map['seat']._objs[0],body._bodies[0]):
                for shape in obj.collision_shapes:
                    shape.set_physical_material(material)
            mu.append([friction,kinetic])
        self.toilet_body=Actor.merge(bodies,name='stall')
        self.seat_art=Articulation.merge(seats,name='stall_seat',merge_links=True)
        self.seat_link=self.seat_art.links_map['seat']
        self._mu_load=torch.tensor(mu)
        if not self.seat_toilet_collision:
            for actor in (self.toilet_body,self.seat_link):
                actor.set_collision_group_bit(group=2,bit_idx=25,bit=1)

    def _after_reconfigure(self,options):
        # SeatDown reads its side-face keypoints from a module path keyed by stall id; serve the merged stall file.
        previous=sd.KEYPOINTS;sd.KEYPOINTS=STALLS/'keypoints.json'
        try:super()._after_reconfigure(options)
        finally:sd.KEYPOINTS=previous
        if self._variable_damping:raise ValueError('The held brake needs constant seat damping (no soft-close, sd_cx_max=0)')
        self._env_stall=torch.tensor([self.stalls.index(s) for s in self.env_toilets],device=self.device)
        self._held=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self._held_torque=torch.zeros(self.num_envs,device=self.device)
        self._held_ratio=torch.zeros(self.num_envs,device=self.device)
        kp=json.loads((STALLS/'keypoints.json').read_text());hook=[]
        for m,stall in zip(self.toilet_meta,self.env_toilets):
            x=min(HOOK_X,float(m['seat']['box_local'][0][1])-.12);row=[]
            for key,sign in (('plus',1.),('minus',-1.)):
                k=kp[stall][key];y,top=(float(np.interp(x,k['x'],k[c])) for c in ('y','z_hi'))
                row.append([x,sign*(abs(y)-HOOK_INSET),top+HOOK_BEHIND,sign*abs(y)])
            hook.append(row)
        self._ear_target=torch.tensor(hook,dtype=torch.float32,device=self.device)   # (N,2,4): +y / -y target xyz, edge y
        self._ears=torch.tensor(EARS,dtype=torch.float32,device=self.device)
        if self.hook_start_library:
            lib=torch.load(ROOT/self.hook_start_library,map_location='cpu',weights_only=False)
            keep=torch.tensor([s in self.stalls for s in lib['stall']],dtype=torch.bool)&lib['valid'][:,-1]
            order=torch.tensor([self.stalls.index(s) if s in self.stalls else -1 for s in lib['stall']])[keep].argsort(stable=True)
            self._lib={k:lib[k][keep][order].to(self.device) for k in ('side','p','yaw','q_start','q_hook','valid')+(('q_grid',) if 'q_grid' in lib else ())}
            self._lib_alphas=torch.as_tensor(lib.get('alphas',torch.linspace(0,1,11)),dtype=torch.float32,device=self.device)
            self._alpha_index_full=int((self._lib_alphas<self.hook_start_alpha_full-1e-6).sum())
            stall=torch.tensor([self.stalls.index(s) for s,k in zip(lib['stall'],keep.tolist()) if k],dtype=torch.long)[order]
            count=torch.bincount(stall,minlength=len(self.stalls))
            self._lib_count,self._lib_offset=count.to(self.device),(count.cumsum(0)-count).to(self.device)
        boxes=[[n['bounds'] for n in m['nodes'] if not any(k in n['name'] for k in ('seat','floor','water'))] for m in self.toilet_meta]
        size=max(map(len,boxes));pad=[[[FAR]*3,[FAR+1]*3]]
        self._fixture_boxes=torch.tensor([b+pad*(size-len(b)) for b in boxes],dtype=torch.float32,device=self.device)   # (N,B,2,3)

    def _validate_start_configuration(self,env_idx,p,yaw,qpos):
        from toilet_seat_rl.reset_geometry import StartGeometry
        if not hasattr(self,'_stall_geometry'):
            first={}
            for i,stall in enumerate(self.env_toilets):first.setdefault(stall,i)
            geometries=[StartGeometry(base.ARM_URDF,self.toilet_meta[first[s]],self.device) if s in first else None for s in self.stalls]
            self._stall_geometry=StallStartGeometry(geometries)
            # Robot link boxes are stall-independent; teacher features read them from here.
            self._start_geometry=next(g for g in geometries if g is not None)
            self.reset_proposals=self.reset_rejections=0
            self.stall_proposals=torch.zeros(len(self.stalls),dtype=torch.long,device=self.device)
            self.stall_rejections=torch.zeros(len(self.stalls),dtype=torch.long,device=self.device)
        # Redraws keep each row's start family (sd_right: j2 < 0, sd_left: j2 > 0, as SeatDown reads the side).
        family=lambda name:torch.tensor(np.deg2rad(sd.START_STATES_SD[name]),device=self.device,dtype=torch.float32)
        start=torch.where((qpos[:,1]<0)[:,None],family('sd_right'),family('sd_left'))
        groups=self._env_stall[env_idx]
        def valid(rows):
            g=groups[rows];ok=self._stall_geometry.valid(p[rows],yaw[rows],qpos[rows],g)
            self.stall_proposals+=torch.bincount(g,minlength=len(self.stalls))
            self.stall_rejections+=torch.bincount(g[~ok],minlength=len(self.stalls))
            return ok
        def bias_hard(indices):
            if not self.hard_start_probability:return
            selected=indices[torch.rand(len(indices),device=self.device)<self.hard_start_probability]
            n=len(selected)
            p[selected,0]=self._hinge[env_idx[selected],0]+base.SEAT_DISTANCE_FROM_TOILET-self.base_xy_noise+torch.rand(n,device=self.device)*(.7*self.base_xy_noise)
            yaw[selected]=np.pi+self.base_yaw_noise*(1/3+torch.rand(n,device=self.device)*2/3)
        pending=torch.arange(len(p),device=self.device)
        bias_hard(pending)
        for attempt in range(100):
            ok=valid(pending)
            self.reset_proposals+=len(pending)
            pending=pending[~ok]
            self.reset_rejections+=len(pending)
            if not len(pending):
                return p,yaw,qpos
            n=len(pending)
            u=lambda *shape:torch.rand(*shape,device=self.device)*2-1
            p[pending,0]=self._hinge[env_idx[pending],0]+base.SEAT_DISTANCE_FROM_TOILET+u(n)*self.base_xy_noise
            p[pending,1]=u(n)*self.base_xy_noise
            yaw[pending]=np.pi+u(n)*self.base_yaw_noise
            qpos[pending]=start[pending]+u(n,7)*self.qpos_noise
            bias_hard(pending)
        raise RuntimeError(f'No collision-free start in 100 rounds for stalls {sorted({self.env_toilets[int(env_idx[i])] for i in pending})}')

    def _initialize_episode(self,env_idx,options):
        super()._initialize_episode(env_idx,options)
        b=len(env_idx)
        if self.held_assignment=='balanced' and b==self.num_envs:held=balanced_held(self._env_stall[env_idx])
        else:held=torch.rand(b,device=self.device)<self.held_probability
        lo,hi=self.held_torque_ratio_range
        ratio=torch.where(held,lo+(hi-lo)*torch.rand(b,device=self.device),torch.zeros(b,device=self.device))
        torque=ratio*self._seat_mg_rho[env_idx]
        self._held[env_idx],self._held_ratio[env_idx],self._held_torque[env_idx]=held,ratio,torque
        joint=self.seat_art.active_joints[0]
        for i,h,t,d in zip(env_idx.tolist(),held.tolist(),torque.tolist(),self._d_base[env_idx].tolist()):
            if h:joint._objs[i].set_drive_properties(0.,self.held_damping,t)
            else:joint._objs[i].set_drive_properties(0.,d)  # default force limit: the free benchmark damper
        hook=self._hook_rows(env_idx,options)
        if self.start_drop>0:
            theta=torch.where(hook,self._th_prev[env_idx],self._th_prev[env_idx]-self.start_drop*torch.rand(b,device=self.device))
            self.seat_art.set_qpos(theta[:,None]);self.seat_art.set_qvel(torch.zeros(b,1,device=self.device))
            self._th_prev[env_idx]=theta
        if self.held_start_probability>0:
            # Training-only start-state curriculum: some held seats begin part-way down, so the final push is seen early.
            low=held&~hook&(torch.rand(b,device=self.device)<self.held_start_probability)
            a,c=self.held_start_range
            theta=torch.where(low,a+(c-a)*torch.rand(b,device=self.device),self._th_prev[env_idx])
            r0,r1=self.held_ratio_target;ratio=torch.where(low,r0+(r1-r0)*torch.rand(b,device=self.device),ratio)
            self._held_ratio[env_idx],self._held_torque[env_idx]=ratio,ratio*self._seat_mg_rho[env_idx]
            for i,t in zip(env_idx[low].tolist(),self._held_torque[env_idx[low]].tolist()):joint._objs[i].set_drive_properties(0.,self.held_damping,t)
            self.seat_art.set_qpos(theta[:,None]);self.seat_art.set_qvel(torch.zeros(b,1,device=self.device))
            self._th_prev[env_idx]=theta
        if hook.any():self._apply_hook_start(env_idx,hook)
        if self.held_ratio_curriculum is not None:
            if not hasattr(self,'_cohort'):
                self._cohort=torch.zeros(self.num_envs,dtype=torch.long,device=self.device)   # 0 waits, 1 runs, 2 ended
                self._cohort_held=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device);self._cohort_success=self._cohort_held.clone()
            start=cohort_starts(self._cohort,env_idx);self._cohort[start]=1;self._cohort_held[start]=self._held[start];self._cohort_success[start]=False
            if not hasattr(self,'_cohort_hook'):self._cohort_hook=torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
            # The frontier: hook starts at the level's floor (a level is judged there, not on the steps already learned).
            if hasattr(self,'_hook_entry'):self._cohort_hook[start]=(self._hook_entry[start]>=0)&(self._hook_alpha[start]<=self.hook_start_alpha_low+1e-6)

    def _hook_rows(self,env_idx,options):
        """Which reset rows start from the hook library; draws their entry and alpha into _hook_entry / _hook_alpha."""
        b=len(env_idx);none=torch.zeros(b,dtype=torch.bool,device=self.device)
        if not hasattr(self,'_lib'):return none
        if not hasattr(self,'_hook_entry'):
            self._hook_entry=torch.full((self.num_envs,),-1,dtype=torch.long,device=self.device);self._hook_alpha=torch.zeros(self.num_envs,device=self.device)
        self._hook_entry[env_idx]=-1
        forced=(options or {}).get('hook_entries')
        if forced is not None:
            self._hook_entry[env_idx]=torch.as_tensor(forced,device=self.device)[:b]
            self._hook_alpha[env_idx]=float(options['hook_alpha']);return torch.ones(b,dtype=torch.bool,device=self.device)
        if self.hook_start_probability<=0:return none
        stall=self._env_stall[env_idx];count=self._lib_count[stall]
        pick=(count>0)&(torch.rand(b,device=self.device)<self.hook_start_probability)
        if not pick.any():return none
        # The grid point first (half at the level's floor, the rest uniform from the floor up), then an entry of the row's
        # stall whose blend is contact-free there: drawing the entry first fell back to alpha = 1 wherever the near-hook
        # blends cut the seat (~2/3 of entries), so the hooked pose carried the cohorts and the new step went unlearned.
        A=self._lib_alphas;k0=int((A<self.hook_start_alpha_low-1e-6).sum())
        k=torch.where(torch.rand(b,device=self.device)<.5,torch.full((b,),k0,device=self.device),torch.randint(k0,len(A),(b,),device=self.device))
        entry=torch.full((b,),-1,dtype=torch.long,device=self.device)
        for _ in range(32):
            draw=self._lib_offset[stall]+(torch.rand(b,device=self.device)*count).long().clamp(max=(count-1).clamp(min=0))
            entry=torch.where((entry<0)&self._lib['valid'][draw,k],draw,entry)
        pick&=entry>=0
        self._hook_entry[env_idx]=torch.where(pick,entry,torch.full_like(entry,-1))
        self._hook_alpha[env_idx]=torch.where(pick,A[k.clamp(min=0)],torch.zeros(b,device=self.device))
        return pick

    def _apply_hook_start(self,env_idx,hook):
        from mani_skill.utils.structs.pose import Pose
        root=self.agent.robot.root.pose;p,q=root.p[env_idx].clone(),root.q[env_idx].clone()
        qpos=self.agent.robot.get_qpos()[env_idx].clone();e=self._hook_entry[env_idx[hook]];a=self._hook_alpha[env_idx[hook]][:,None]
        L=self._lib;yaw=L['yaw'][e]
        p[hook]=L['p'][e];q[hook]=torch.stack([torch.cos(yaw/2),torch.zeros_like(yaw),torch.zeros_like(yaw),torch.sin(yaw/2)],1)
        if 'q_grid' in L:   # waypoint libraries: the pose at each grid point (the way round the edge, not a straight blend)
            k=(self._lib_alphas[None]-a).abs().argmin(1);qpos[hook]=L['q_grid'][e,k]
        else:qpos[hook]=L['q_start'][e]+a*(L['q_hook'][e]-L['q_start'][e])
        self.agent.robot.set_root_pose(Pose.create_from_pq(p,q));self.agent.reset(qpos)
        ctrl=self._arm_ctrl()
        if hasattr(ctrl,'reset_envs'):ctrl.reset_envs(env_idx,qpos)
        if self.qvel_obs=='diff':self._q_prev_step[env_idx]=qpos
        side=self._side[env_idx].clone();side[hook]=L['side'][e];self._side[env_idx]=side;self._start_left[env_idx]=side<0
        theta=torch.where(hook,self._theta_rest[env_idx]-base.DEG,self._th_prev[env_idx])
        self.seat_art.set_qpos(theta[:,None]);self.seat_art.set_qvel(torch.zeros(len(env_idx),1,device=self.device))
        self._th_prev[env_idx]=theta

    def _apply_soft_close(self):
        # SeatDown assumes the free damper twice: the rim-impact extrapolation's terminal speed m*g*x/D, and the
        # support-torque residual D*omega. During the call a held row reports held_damping, so a held seat is never
        # credited a free fall; the residual then gets the saturated brake torque instead of held_damping*omega.
        free=self._D_cur
        self._D_cur=torch.where(self._held,torch.full_like(free,self.held_damping),free)
        try:super()._apply_soft_close()
        finally:self._D_cur=free
        om=self.seat_art.qvel[:,0]
        brake=brake_torque(om,self.held_damping,self._held_torque)
        self._sup_Dw+=torch.where(self._held,brake-self.held_damping*om,torch.zeros_like(om))

    def _hook(self,theta):
        """Ear-to-target vectors (N,2,3) in the seat frame, the nearer ear's path length to its target and whether an ear
        hooks the seat. An ear not yet behind the top face is measured via the point HOOK_AROUND outside the edge at hook
        depth: the straight line runs through the seat, and a straight distance stalls the reach ~2.5 cm short at the edge."""
        tip=self.agent.tip.pose
        ears=torch.einsum('nij,kj->nki',base.quaternion_to_matrix(tip.q),self._ears)+tip.p[:,None]
        local=torch.einsum('nji,nkj->nki',self._seat_R(theta),ears-self._hinge[:,None])
        target=torch.where((self._side>0)[:,None],self._ear_target[:,0],self._ear_target[:,1])
        vec=local-target[:,None,:3]
        around=torch.stack([target[:,0],target[:,3].sign()*(target[:,3].abs()+HOOK_AROUND),target[:,2]],-1)[:,None]
        behind=local[...,2]>target[:,None,2]-HOOK_BEHIND
        path=torch.where(behind,vec.norm(dim=-1),(local-around).norm(dim=-1)+(around-target[:,None,:3]).norm(dim=-1))
        inside=(target[:,None,3].sign()*local[...,1]).lt(target[:,None,3].abs())&(target[:,None,3].sign()*local[...,1]).gt(target[:,None,3].abs()-.05)
        depth=local[...,2]-(target[:,None,2]-HOOK_BEHIND)   # behind the top face, by at most 4 cm
        hooked=(depth>0)&(depth<.04)&inside&(local[...,0]>.12)&(local[...,0]<target[:,None,0]+.15)
        # Blocked: an ear just in front of the top face (< 5 cm, over the seat) but already inside the edge presses the seat's front, the
        # dead end of stall_hook_stage1_way_seed0 at alpha .875 (ear 1.3 cm inside, 2.6 cm in front); depth inside, <= 2 cm.
        near=~behind&(local[...,2]>target[:,None,2]-HOOK_BEHIND-.05)&(local[...,0]>.12)&(local[...,0]<target[:,None,0]+.15)
        blocked=(near*(target[:,None,3].abs()-target[:,None,3].sign()*local[...,1]).clamp(0,.02)/.02).amax(1)
        # Round the edge: an ear behind the top face (< 4 cm) at the edge (up to 5 cm inside or 4 cm outside), over the seat.
        lateral=target[:,None,3].sign()*local[...,1]-target[:,None,3].abs()
        rounded=(depth>0)&(depth<.04)&(lateral>-.05)&(lateral<.04)&(local[...,0]>.12)&(local[...,0]<target[:,None,0]+.15)
        return vec,path.amin(1),hooked.any(1),blocked,rounded.any(1)

    def evaluate(self):
        info=super().evaluate()
        info['hook_vectors'],info['hook_distance'],info['hooked'],info['hook_blocked'],info['hook_rounded']=self._hook(info['seat_theta'])
        info['seat_held']=self._held.clone()
        info['held_torque']=self._held_torque.clone()
        info['stall_index']=self._env_stall.clone()
        return info

    def _fixture_clearance(self):
        if not hasattr(self,'_robot_parts'):
            names=sorted({n for n,_ in self._start_geometry.parts if n!='tool_blade'})
            self._robot_parts=[(self.agent.robot.links_map[n],torch.stack([c for m,c in self._start_geometry.parts if m==n]).flatten(0,1)) for n in names]
        pts=torch.cat([torch.einsum('nij,kj->nki',base.quaternion_to_matrix(l.pose.q),c)+l.pose.p[:,None] for l,c in self._robot_parts],1)
        lo,hi=self._fixture_boxes[:,None,:,0],self._fixture_boxes[:,None,:,1];q=pts[:,:,None]
        return ((lo-q).clamp(min=0)+(q-hi).clamp(min=0)).norm(dim=-1).amin((1,2))

    def _staged(self,action,info):
        th,om=info['seat_theta'],info['seat_omega'];d=info['hook_distance']
        R=base.quaternion_to_matrix(self.agent.tip.pose.q);S=self._seat_R(th)
        align=(R[:,:,2]*hook_direction(S,self._side)).sum(-1).clamp(0,1)
        reach=(.5*(1-torch.tanh(3*d))+.5*(1-torch.tanh(20*d)))*(.6+.4*align)
        tip=self._theta_balance-base.DEG
        # As seat-up's opening-torque term: torque that closes the seat pays before it moves (a held seat does not move
        # until the push beats its brake; without it a held seat looked like a dead end and the arm backed off).
        push=.5*torch.tanh(info['tau_open']/2);hooked=info['hooked'].float()
        up=self.hook_reach_weight*reach+self.hook_rounded_weight*info['hook_rounded'].float()+.5*hooked+push+5*((self._theta_rest-th)/(self._theta_rest-tip)).clamp(0,1).sqrt()
        closed=th<=sd.CLOSED
        retreat=(info['d_seat']/max(self.success_retreat,1e-3)).clamp(0,1);rest=(closed&(om.abs()<.1)).float()
        down=7.5+((tip-th)/(tip-sd.CLOSED)).clamp(0,1).sqrt()+torch.where(closed,.75*retreat+.75*rest,.5*reach+push)
        r=torch.where(th<tip,down,up-self.hook_block_weight*info['hook_blocked'])
        r=torch.where(info['success'],torch.full_like(r,self.REWARD_MAX),r)
        if action is not None:
            a=action.clamp(-1,1);r=r-.05*(a-self._prev_action).square().sum(-1);self._prev_action=a.detach().clone()
        r=r-self.tip_speed_weight*(info['tip_speed']-self.tip_speed_limit).clamp(min=0)
        r=r-self.force_weight*torch.tanh((info['blade_seat_force']-self.force_limit).clamp(min=0)/self.force_limit)
        if self.self_clear_weight>0:
            r=r-self.self_clear_weight*((self.self_clear_margin-info['platform_clearance']).clamp(min=0)/self.self_clear_margin).clamp(max=2).square()
        if self.fixture_clear_weight>0:
            r=r-self.fixture_clear_weight*((self.fixture_clear_margin-self._fixture_clearance()).clamp(min=0)/self.fixture_clear_margin).clamp(max=2).square()
        return torch.where(info['fail'],torch.full_like(r,-5.),r)

    def compute_dense_reward(self,obs,action,info):
        if self.held_ratio_curriculum is not None:self._curriculum_step(info)
        if self.staged_reward:return self._staged(action,info)
        if self.reward_profile!='success_probability':return super().compute_dense_reward(obs,action,info)
        # env.py's success_probability transition with a configurable closing-progress potential (0.1 there): a held seat
        # closes only as far as it is pushed. The potential telescopes (gamma=1), so success and failure keep their value.
        from toilet_seat_rl.rewards import probability_transition
        potential=self.grab_potential_weight*(1-torch.tanh(3*info['d_grab']))   # 0: no pull toward the legacy side-face grab point
        potential+=self.closing_potential_weight*((self._theta_rest-info['seat_theta'])/self._theta_rest).clamp(0,1)
        potential+=self.hook_potential_weight*(1-info['hook_distance']/self.hook_radius).clamp(min=0)+self.hooked_weight*info['hooked'].float()
        reward,self._reward_potential=probability_transition(potential,self._reward_potential,
            info['success'],info['fail'],self.elapsed_steps>=HORIZON,action=action,
            previous_action=self._prev_action,blade_force=info['blade_seat_force'],force_limit=self.force_limit)
        if self.force_cost_weight:
            reward=reward-self.force_cost_weight*((info['blade_seat_force']-self.force_limit)/self.force_limit).clamp(0,4)
        if self.held_progress_credit:
            timeout=(self.elapsed_steps>=HORIZON)&~info['success']&~info['fail']
            progress=((self._theta_rest-info['seat_theta'])/self._theta_rest).clamp(0,1)
            reward=reward+self.held_progress_credit*progress*(timeout&self._held)
        if self.contact_fail_weight:
            # A forbidden contact otherwise costs what a timeout costs (-1): pressing on with the tool body risks nothing.
            reward=reward-self.contact_fail_weight*(info['fail']&info['forbidden_contact']).float()
        if self.free_fail_weight:
            # The push before balance is shared (it cannot tell held from free), so pushing deeper for held seats is paid for by
            # free seats hit by their own fall; pricing a free seat's failure or timeout above a held one's keeps that push
            # free-safe and leaves held seats to gain after balance, where a seat that stops shows it is held.
            end=info['fail']|((self.elapsed_steps>=HORIZON)&~info['success'])
            reward=reward-self.free_fail_weight*(end&~self._held).float()
        if self.sweep_clear_weight:
            # Past balance a free seat falls (a held one once pushed past asin(ratio)): the tool body must be out of its swing.
            # It falls into the body 3-16 steps past balance, too soon to move away, and before balance the push cannot tell
            # free from held (both move with the blade), so sweep_clear_lead_deg starts the cost that much before balance.
            past=info['seat_theta']<self._theta_balance+self.sweep_clear_lead
            reward=reward-self.sweep_clear_weight*past*self._sweep_intrusion(info['seat_theta'])
        if action is not None:self._prev_action=action.clamp(-1,1).detach().clone()
        return self.REWARD_MAX*reward

    def _sweep_intrusion(self,theta):
        if not hasattr(self,'_sweep_body'):   # padded FAR boxes never pass the radius test
            self._sweep_body=torch.stack([p for name,p in self._start_geometry.parts if name=='tool_body'])
            self._sweep_parts=torch.tensor(padded_part_bounds(self.toilet_meta),dtype=torch.float32,device=self.device)
        pose=self.agent.robot.links_map['tool_body'].pose
        world=torch.einsum('nij,ckj->ncki',base.quaternion_to_matrix(pose.q),self._sweep_body)+pose.p[:,None,None]
        local=torch.einsum('nji,nckj->ncki',self._seat_R(theta),world-self._hinge[:,None,None]).flatten(1,2)
        return sweep_intrusion(local,theta,self._sweep_parts)

    def _curriculum_step(self,info):
        ended=info['success']|info['fail']|(self.elapsed_steps>=HORIZON)
        if self.stats_block:
            if not hasattr(self,'_stats'):self._stats,self._stats_steps=torch.zeros(2,4,dtype=torch.long,device=self.device),0
            self._stats+=mode_outcomes(ended,info['success'],info['fail'],info['forbidden_contact'],self._held);self._stats_steps+=1
            if self._stats_steps%self.stats_block==0:
                (f,h),k=self._stats.tolist(),('success','contact','guard','timeout');self._stats.zero_()
                print(json.dumps(dict(mode_stats=self._stats_steps//self.stats_block,level=self.curriculum_level,free=dict(zip(k,f)),held=dict(zip(k,h)))),flush=True)
        finish=ended&(self._cohort==1)
        self._cohort_success|=finish&info['success'];self._cohort[finish]=2
        if self.curriculum_level>=self.curriculum_levels or not bool((self._cohort==2).all()):return
        h,ok=self._cohort_held,self._cohort_success
        if self.hook_start_probability>0 and self._cohort_hook.any():   # judge the frontier: hook starts at the floor
            ok,h=ok[self._cohort_hook],h[self._cohort_hook]
        held,free=float(ok[h].float().mean()) if h.any() else 1.,float(ok[~h].float().mean()) if (~h).any() else 1.
        self._cohort.zero_();self._cohort_success.zero_()
        if self.free_fail_target is not None:self.free_fail_weight=free_fail_price(self.free_fail_weight,self.free_fail_target,free)
        print(json.dumps(dict(curriculum_cohort=self.curriculum_level,held_success=held,free_success=free,free_fail_weight=self.free_fail_weight)),flush=True)
        if held<self.curriculum_promote or free<self.curriculum_promote_free:return
        self.curriculum_level+=1;f=self.curriculum_level/self.curriculum_levels
        self.held_torque_ratio_range=curriculum_range(self.curriculum_start,self.held_ratio_target,f,self.curriculum_geometric)
        self.start_drop=self.start_drop_full*(1-f);self.held_start_probability=self.held_start_full*(1-f)
        if hasattr(self,'_lib_alphas'):self.hook_start_alpha_low=float(self._lib_alphas[round(self._alpha_index_full*(1-f))])
        print(json.dumps(dict(curriculum_level=self.curriculum_level,held_torque_ratio_range=self.held_torque_ratio_range,
            start_drop_deg=self.start_drop/base.DEG,held_start_probability=self.held_start_probability,
            hook_start_probability=self.hook_start_probability,hook_start_alpha_low=self.hook_start_alpha_low)),flush=True)

    def _get_obs_extra(self,info):
        obs=super(MeasuredSeatReleaseEnv,self)._get_obs_extra(info)
        if self.collision_observations and self.obs_mode_struct.use_state:
            if not hasattr(self,'_collision_features'):self._collision_features=StallCollisionFeatures(self)
            obs['release_geometry']=self._collision_features(self,info)
        if self.hook_observations and self.obs_mode_struct.use_state:
            obs['hook']=torch.cat([info['hook_vectors'].flatten(1).div(.2).clamp(-4,4),info['hooked'][:,None].float()],1)
        if self.clock_switch_step is not None and self.obs_mode_struct.use_state:   # appended last, raw 0/1
            obs['episode_clock']=(self.elapsed_steps>=self.clock_switch_step).float()[:,None]
        return obs

    def _tool_seat_clearance(self,theta):
        if not hasattr(self,'_tool_parts'):
            self._tool_parts={link:torch.stack([p for name,p in self._start_geometry.parts if name==link])
                              for link in self.tool_clear_links}
            self._row_part_bounds=torch.tensor(padded_part_bounds(self.toilet_meta),dtype=torch.float32,device=self.device)
        parts=[]
        for link,corners in self._tool_parts.items():
            pose=self.agent.robot.links_map[link].pose
            parts.append(torch.einsum('nij,ckj->ncki',base.quaternion_to_matrix(pose.q),corners)+pose.p[:,None,None])
        world=torch.cat(parts,1)
        local=torch.einsum('nji,nckj->ncki',self._seat_R(theta),world-self._hinge[:,None,None])
        lo,hi=local.amin(2),local.amax(2)
        gap=torch.maximum(self._row_part_bounds[:,None,:,0]-hi[:,:,None],lo[:,:,None]-self._row_part_bounds[:,None,:,1]).clamp(min=0)
        return gap.norm(dim=-1).amin((1,2))


_release_targets=auxiliary.ReleaseTargets.from_env.__func__


def _stall_release_targets(cls,env,names):
    u=env.unwrapped
    if not isinstance(u,StallSeatCloseEnv):return _release_targets(cls,env,names)
    rest,balance=u._theta_rest,u._theta_balance
    if not torch.allclose(rest,rest[0].expand_as(rest)):raise AssertionError('Release targets need one rest angle')
    if float(balance.max()-balance.min())>.5*base.DEG:raise AssertionError('Balance angles differ by more than 0.5 deg')
    u._theta_balance=balance.median().expand_as(balance)
    try:return _release_targets(cls,env,names)
    finally:u._theta_balance=balance


auxiliary.ReleaseTargets.from_env=classmethod(_stall_release_targets)
