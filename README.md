# State-dependent policy regularization

Code for the paper *State-dependent policy regularization for extending robotic contact-rich manipulation skills under
changing physical conditions*.

A diffusion policy is distilled into a policy with privileged observations, which is fine-tuned with PPO under a
state-dependent penalty on the deviation from the reference mean actions, and then distilled into a recurrent depth-based
policy.

| Folder | Experiments |
|---|---|
| [`seat_closing/`](seat_closing) | the main task: closing a hinged seat with a free or a resisted hinge |
| [`pickcube/`](pickcube) | the controlled comparison of the learning stages on ManiSkill3 PickCube-v1 |

## Where things are

| In the paper | Code |
|---|---|
| State-dependent weight and penalty | `seat_closing/src/lerobot_benchmark/distill/ppo.py`, class `SeatAngleAnchor` |
| PPO trainer | `seat_closing/third_party/toilet_seat_rl_sd_v2/src/toilet_seat_rl/tcp_ppo.py` |
| Distillation of the diffusion policy (DAgger) | `distill/dagger.py`, `distill/expert.py` |
| Recurrent depth students S1, S2, S3, S8 | `distill/student.py`, `toilet_seat_rl/tcp_student.py` |
| Termination head | `distill/student.py`, `toilet_seat_rl/tcp_student_aux.py` |
| Hybrid policies 1 and 2 | `distill/hybrid.py` |
| Scripted controller | `toilet_seat_rl/tcp_hook_expert.py` |
| Simulation environment | `toilet_seat_rl/tcp_env.py`, `toilet_seat_rl/stall_env.py` |
| Engagement margin and shifted seat geometry | `distill/margin.py` |
| Real-robot recordings, refit of the termination head | `seat_closing/scripts/robot_dumps/` |
| PickCube: training, evaluation, protocol | `pickcube/src/`, `pickcube/scripts/`, `pickcube/configs/protocol.json` |

`distill/` is `seat_closing/src/lerobot_benchmark/distill/`; `toilet_seat_rl/` is
`seat_closing/third_party/toilet_seat_rl_sd_v2/src/toilet_seat_rl/`. In the code a resisted hinge is called *held* and the
penalty is called the *anchor*.

## Not included

- The robot model and the stall meshes (`seat_closing/third_party/toilet_seat_rl_sd_v2/assets/`). The seat environments
  need them, so the seat-closing experiments do not run from this repository alone.
- The reference diffusion policy and its inference stack. `lerobot_benchmark/policy/seat_policy.py` describes the interface
  the distillation expects.
- Checkpoints, demonstrations, robot recordings and raw results.

Some comments refer to internal notes and repositories that are not part of this release.

## Seat closing

Python 3.12, PyTorch 2.11, ManiSkill 3.0.1, SAPIEN 3.0.3; the experiments ran on one RTX 4090. Run everything from
`seat_closing/`.

```bash
uv sync
uv run pytest tests -m "not gpu"      # one test needs the robot model
```

Distillation of the diffusion policy:

```bash
scripts/distill_rounds.sh outputs/distill/sd_dit_v1 --slot 4
```

The three PPO stages, each started from the last checkpoint of the previous one. Stage 2 was stopped after 26.1 million
steps.

```bash
ANCHOR="--anchor-coef 0.3 --anchor-full-deg 88 --anchor-free-deg 84 --anchor-floor 0.0 --anchor-stuck-force 2.0 --anchor-stuck-omega 0.01"
COMMON="--teacher outputs/distill/sd_dit_v1/last.pt --learning-rate 2e-5 --eval-freq 100 --held-failure-credit 0.8 $ANCHOR"

scripts/ppo_run.sh outputs/ppo/teacher_curr_v1 $COMMON --seed 1 --physics-seed 182001 \
  --total-timesteps 80000000 --critic-warmup-iters 20 --reset-logstd -2.5 \
  --env '{"held_ratio_curriculum":[0.2,0.4],"curriculum_levels":12,"curriculum_geometric":true,"curriculum_promote":0.6,"curriculum_promote_free":0.6,"held_progress_credit":0.8,"free_fail_weight":1.0,"contact_fail_weight":0.0,"stats_block":640}'

scripts/ppo_run.sh outputs/ppo/teacher_curr_v2 $COMMON --seed 2 --physics-seed 183001 \
  --start outputs/ppo/teacher_curr_v1/last.pt --total-timesteps 60000000 --critic-warmup-iters 10 \
  --env '{"held_ratio_curriculum":[1.034,2.146],"curriculum_levels":1,"curriculum_geometric":true,"curriculum_promote":0.6,"curriculum_promote_free":0.6,"held_progress_credit":0.8,"free_fail_weight":1.0,"contact_fail_weight":0.0,"force_cost_weight":0.002,"stats_block":640}'

scripts/ppo_run.sh outputs/ppo/teacher_curr_v3 $COMMON --seed 3 --physics-seed 184001 \
  --start outputs/ppo/teacher_curr_v2/last.pt --total-timesteps 34000000 --critic-warmup-iters 10 \
  --env '{"held_ratio_curriculum":[1.2,2.5],"curriculum_levels":1,"curriculum_geometric":true,"curriculum_promote":0.6,"curriculum_promote_free":0.6,"held_progress_credit":0.8,"free_fail_weight":1.0,"contact_fail_weight":0.0,"force_cost_weight":0.02,"stats_block":640}'
```

`--uniform-anchor` gives the same weight in every state.

The depth students:

```bash
TEACHER="--teacher outputs/ppo/teacher_curr_v3/final.pt"

scripts/student_run.sh outputs/student/curr_v3_s1 $TEACHER

scripts/student_run.sh outputs/student/curr_v3_s2 $TEACHER --start outputs/student/curr_v3_s1/last.pt \
  --seed 43001 --physics-seed 44001 --iters 1000 --beta-initial 0.5 --beta-hold-iters 0 --beta-decay-iters 200 \
  --shift-px 4 --scale-range 0.04 --hole-share 0.08

scripts/student_run.sh outputs/student/curr_v3_s3 $TEACHER --start outputs/student/curr_v3_s2/last.pt \
  --seed 45001 --physics-seed 46001 --iters 600 --beta-initial 0.5 --beta-hold-iters 0 --beta-decay-iters 150 \
  --shift-px 4 --scale-range 0.04 --hole-share 0.08 --upper-wall-range 0.9
```

Evaluation:

```bash
uv run seat-distill task-eval --checkpoint outputs/ppo/teacher_curr_v3/final.pt       # 510 held-out episodes
uv run seat-distill student-eval --checkpoint outputs/student/curr_v3_s1/last.pt --corrupt scale=0.97
uv run seat-distill student-motion --checkpoint outputs/student/curr_v3_s1/last.pt $TEACHER --num-envs 204
uv run seat-distill hook-reserve --checkpoint outputs/ppo/teacher_curr_v3/final.pt    # margin, shifted seat geometry
```

## PickCube

Run from `pickcube/`. The runner uses `pickcube/.venv` and refuses to start if a file listed in
`configs/frozen_manifest.json` has changed.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
mkdir -p data runs reports
.venv/bin/python scripts/run_suite.py          # 27 training runs and 72 evaluations
.venv/bin/python scripts/audit_results.py
.venv/bin/python scripts/finalize_report.py
```

The demonstrations come from an auxiliary state-based PPO expert. Its training code is `vendor/source_expert_v1/`; the suite
expects its checkpoint, selected at 5.12 million steps, in `runs/source_expert_selected/`.

`vendor/ppo_reference.py` is the PPO baseline of [ManiSkill](https://github.com/mani-skill/ManiSkill), kept with its license
in `vendor/LICENSE`.
