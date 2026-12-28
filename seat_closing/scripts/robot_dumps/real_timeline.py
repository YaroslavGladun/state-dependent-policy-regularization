"""Step timeline of one robot run of the sd_tcp_rl control. real_timeline.py <run dir> [every]"""
import glob, sys
import numpy as np
np.set_printoptions(precision=2, suppress=True)
run = sys.argv[1]; every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
files = sorted(glob.glob(run + "/step_*.npz"))
steps = [np.load(f, allow_pickle=True) for f in files]
n = len(steps)
q0 = np.degrees(np.asarray(steps[0]["joints"], dtype=float))
print(run, "| steps", n, "| start joints deg", q0.round(1), "| keys", sorted(steps[0].files)[:6], "...")
torque = np.abs(np.stack([np.asarray(s["joint_torques"], dtype=float) for s in steps]))
tip = np.stack([np.asarray(s["proprio"], dtype=float)[14:17] for s in steps])
act = np.stack([np.asarray(s["tcp_action"], dtype=float) for s in steps])
print("torque max per joint over the run (N·m):", torque.max(0).round(1), "| at steps", torque.argmax(0))
print("tip travel (m):", round(float(np.linalg.norm(np.diff(tip, axis=0), axis=1).sum()), 2), "| tip start", tip[0].round(3), "end", tip[-1].round(3),
      "| x max %.3f at step %d, z min %.3f at step %d" % (tip[:, 0].max(), tip[:, 0].argmax(), tip[:, 2].min(), tip[:, 2].argmin()))
print(" step   t   | action xyz        |a|  | tip x     y     z   | torque max (joint) | near%  <0.35%  hole% | theta closed clear")
for i in list(range(0, n, every)) + [n - 1]:
    s = steps[i]
    d = np.asarray(s["sampled_depth_mm"], dtype=float) / 1000
    print("%5d %5.1f | %+.2f %+.2f %+.2f  %.2f | %.3f %+.3f %.3f | %5.1f (%d)        | %4.0f  %4.0f   %4.0f  | %4.0f  %5.2f  %4.1f" % (
        i, i / 15, act[i, 0], act[i, 1], act[i, 2], np.linalg.norm(act[i, :3]), tip[i, 0], tip[i, 1], tip[i, 2], torque[i].max(), torque[i].argmax() + 1,
        100 * ((d >= 0.35) & (d <= 0.45)).mean(), 100 * ((d > 0) & (d < 0.35)).mean(), 100 * (d == 0).mean(),
        np.degrees(float(s["pred_theta_rad"])), float(s["pred_closed"]), 100 * float(s["pred_clearance_m"])))
