"""A seat-down head fitted on simulated rollouts and on the labelled robot frames of 2026-11-12, tested run by run on a
run it did not see.

The actor is frozen; only the head's four tensors change. Robot frames are labelled from the depth analysis
(outputs/student/real_runs_20261112/labels.json: when the seat first moved and when it left the raised position): raised
before it moves, closed from 0.8 s after it has gone (or the last 6 steps of a run the robot's rule ended), "not closed"
in between; only the seat-angle fields and `closed` are fitted on them, the blade clearance stays the simulator's.
Simulated rows (the student's rollouts with its camera offsets, plus immovable seats) keep what the head knew.

    uv run python scripts/robot_dumps/real_head.py <student_aux.pt with a simulated head> <out.pt | -> [weight of the robot frames]
"""
import copy, glob, json, math, sys
from pathlib import Path
import numpy as np, torch
from lerobot_benchmark.distill import student as S
from toilet_seat_rl import tcp_student_aux as aux
from toilet_seat_rl.tcp_action_contract import action_contract

LABELS = json.load(open(Path(__file__).resolve().parents[2] / "outputs/student/real_runs_20261112/labels.json"))
MOVED_FALLBACK = {"20261112_141731_357978": 100, "20261112_142157_781409": 100, "20261112_142254_183645": 110}
REST = math.radians(95.0)
device = torch.device("cuda")
ck, _ = S.vendored.checkpoint_bytes(sys.argv[1])
student = S.vendored.load_tcp_student(ck, "cuda")
weight = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
torch.manual_seed(0); np.random.seed(0)

# ---- the robot frames: features of the frozen actor, labels where the seat's state is known
runs = {}
for name, lab in sorted(LABELS.items()):
    files = sorted(glob.glob(str(Path.home() / f"robot_dumps/sd_tcp_rl/48/{name}/step_*.npz")))
    steps = [np.load(f, allow_pickle=True) for f in files]
    image = torch.as_tensor(np.stack([s["image"] for s in steps]), device=device)
    proprio = torch.as_tensor(np.stack([s["proprio"] for s in steps]), dtype=torch.float32, device=device)
    with torch.no_grad():
        x = student.features(image, proprio)[0]
    n = len(steps)
    y = torch.zeros(n, 10, device=device); mask = torch.zeros(n, 10, device=device)
    kind, gone = lab["kind"][0], lab["gone"]
    moved = lab.get("moved") or MOVED_FALLBACK.get(name)
    raised_until = (moved - 10) if moved else ((gone - 30) if gone else n)
    not_closed_until = (gone - 5) if gone else (n if kind in ("C", "s") else n - 25)
    closed_from = (gone + 12) if gone else (n - 6 if kind == "A" else n + 1)
    for i in range(1, n):                                       # step 0 is the probe from the forward pose
        if i < raised_until:
            y[i, :4] = torch.tensor([1.0, math.sin(REST), math.cos(REST), 0.0], device=device); mask[i, [0, 1, 2, 3, 5]] = 1
        elif i < not_closed_until:
            mask[i, 5] = 1                                       # moving or held part-way: only "not closed" is known
        elif i >= closed_from:
            y[i, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0], device=device); y[i, 5] = 1.0; mask[i, [0, 1, 2, 3, 5]] = 1
    runs[name] = dict(x=x, y=y, mask=mask, kind=lab["kind"], gone=gone, n=n, closed_from=closed_from)
print("robot frames:", sum(r["n"] for r in runs.values()), "| labelled closed:", int(sum((r["y"][:, 5] * r["mask"][:, 5]).sum() for r in runs.values())),
      "| labelled not closed:", int(sum(((1 - r["y"][:, 5]) * r["mask"][:, 5]).sum() for r in runs.values())))

# ---- simulated rows, as the sim head was trained on (a smaller sample: the head only has to keep what it knows)
_, adapter = action_contract(ck)
spec = ck["model"]
kwargs = dict(ck["metadata"]["env_kwargs"], physics_seed=65_001)
env = S.vendored.camera_env(64, kwargs, adapter, spec, fast_kinematics=True)
index = aux.label_indices(S.vendored.check_layout(env))
S.offset_camera(env, 5, 0.05, 0.08, 0.0, 0.0, 0.9, 480.0)
xs, ys, _ = aux.collect(student, env, 1200, 66_001, 0.05, 0.5, index, device)
env.close()
env = S.vendored.camera_env(48, dict(kwargs, held_assignment="bernoulli", held_probability=1.0, held_torque_ratio_range=[6.0, 10.0], physics_seed=65_002), adapter, spec, fast_kinematics=True)
S.offset_camera(env, 5, 0.05, 0.08, 0.0, 0.0, 0.9, 480.0)
xs2, ys2, _ = aux.collect(student, env, 700, 66_002, 0.05, 0.5, index, device)
env.close()
xs, ys = torch.cat([xs, xs2]), torch.cat([ys, ys2])
perm = torch.randperm(len(xs), device=device)
val, tr = perm[:20000], perm[20000:]
print("simulated rows:", len(xs))

def sim_accuracy(head):
    with torch.no_grad():
        p = head(xs[val])
    return float(((p[:, 5] > 0.5) == (ys[val][:, 5] > 0.5)).float().mean()), float((p[:, 0] - ys[val][:, 0]).abs().mean() * 95)

def fit(names, iters=500):
    head = copy.deepcopy(student.aux)
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    opt = torch.optim.Adam(head.parameters(), lr=3e-4)
    pool = [(runs[k]["x"], runs[k]["y"], runs[k]["mask"]) for k in names]
    groups = []                                                   # per run and per label, so that long runs do not dominate
    for x, y, m in pool:
        for flag in (0.0, 1.0):
            rows = ((m[:, 5] > 0) & (y[:, 5] == flag)).nonzero().flatten()
            if len(rows):
                groups.append((x, y, m, rows))
    for _ in range(iters):
        b = tr[torch.randint(len(tr), (2048,), device=device)]
        loss = (head(xs[b]) - ys[b]).square().mean()
        xr, yr, mr = [], [], []
        for x, y, m, rows in groups:
            pick = rows[torch.randint(len(rows), (24,), device=device)]
            xr.append(x[pick]); yr.append(y[pick]); mr.append(m[pick])
        xr, yr, mr = torch.cat(xr), torch.cat(yr), torch.cat(mr)
        loss = loss + weight * (((head(xr) - yr).square() * mr).sum() / mr.sum())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return head.eval()

def rule(head, run, threshold):
    with torch.no_grad():
        a = head(run["x"])
    closed, omega, clear = a[:, 5], a[:, 3] * 4, a[:, 4] * 0.2
    ok = ((closed >= threshold) & (omega.abs() <= 0.6) & (clear >= 0.05)).tolist()
    streak = 0
    for i, flag in enumerate(ok):
        streak = streak + 1 if flag else 0
        if streak >= 8:
            return i, a
    return -1, a

def score(heads, thresholds=(0.5, 0.3)):
    for threshold in thresholds:
        tally = dict(fired_right=0, fired_early=0, silent_wrong=0, silent_right=0); notes = []
        for name, run in runs.items():
            fire, a = rule(heads[name], run, threshold)
            down = run["kind"][0] in ("A", "B")
            edge = run["gone"] if run["gone"] is not None else (run["n"] - 12 if run["kind"][0] == "A" else run["n"])
            if fire >= 0 and (not down or fire < edge - 15):
                tally["fired_early"] += 1; notes.append(f"{name[9:15]} early at {fire}")
            elif fire >= 0:
                tally["fired_right"] += 1
                if run["gone"] is not None: notes.append(f"{name[9:15]} +{(fire - edge) / 15:.1f}s")
            elif down:
                tally["silent_wrong"] += 1; notes.append(f"{name[9:15]} silent (closed max after {float(a[edge:, 5].max()):.2f})")
            else:
                tally["silent_right"] += 1
        print(f"   closed >= {threshold}: {tally} | {'; '.join(notes)}")

print("sim head: closed accuracy on simulated rows %.3f, seat-angle error %.1f deg" % sim_accuracy(student.aux))
score({name: student.aux for name in runs})
print("heads fitted with the robot frames, each run judged by a head that did not see it (weight %.1f):" % weight)
loo = {name: fit([k for k in runs if k != name]) for name in runs}
print("   on simulated rows: closed accuracy %.3f, seat-angle error %.1f deg (first fold)" % sim_accuracy(next(iter(loo.values()))))
score(loo)
final = fit(list(runs))
print("head fitted with all 16 runs: closed accuracy on simulated rows %.3f, seat-angle error %.1f deg" % sim_accuracy(final))
score({name: final for name in runs})
if sys.argv[2] != "-":
    out = dict(ck)
    state = dict(ck["student"])
    for key, value in final.state_dict().items():
        state["aux." + key] = value.detach().cpu()
    out["student"] = state
    out["aux_training"] = dict(ck.get("aux_training", {}), robot_frames=dict(runs=sorted(runs), weight=weight, note="head refitted with labelled robot frames of 2026-11-12 (robot 48)"))
    from toilet_seat_rl.checkpoints import atomic_save
    atomic_save(out, sys.argv[2])
    print("saved", sys.argv[2])
