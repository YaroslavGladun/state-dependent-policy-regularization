"""Contact sheet of one real-robot run: raw depth frames (colour = distance, black = no depth) with the old policy's
own readings written on them.   python real_sheet.py <run dir> <out.png> [<frames>] [<first step> <last step>]"""
import glob, sys
import cv2, numpy as np

run, out = sys.argv[1], sys.argv[2]
count = int(sys.argv[3]) if len(sys.argv) > 3 else 12
files = sorted(glob.glob(run + "/step_*.npz"))
lo, hi = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, len(files) - 1)
picks = np.unique(np.round(np.linspace(lo, hi, count)).astype(int))
tiles = []
for k in picks:
    s = np.load(files[k], allow_pickle=True)
    d = s["sampled_depth_mm"].astype(np.float32) / 1000.0
    v = np.clip((1.5 - d) / (1.5 - 0.15), 0, 1)                       # near = warm, far = cold
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[d == 0] = 0
    img = cv2.resize(img, (480, 360), interpolation=cv2.INTER_NEAREST)
    a = np.asarray(s["tcp_action"], dtype=float)
    lines = [f"step {k}  t {k / 15:.1f} s", f"seat (policy's guess) {np.degrees(float(s['pred_theta_rad'])):.0f} deg, closed {float(s['pred_closed']):.2f}",
             f"action xyz {a[0]:+.2f} {a[1]:+.2f} {a[2]:+.2f}", f"holes {100 * float((d == 0).mean()):.0f}%  torque max {np.abs(s['joint_torques']).max():.0f} Nm"]
    for row, text in enumerate(lines):
        for dx, dy in ((-1, -1), (-1, 1), (1, -1), (1, 1), (0, 1), (1, 0), (0, -1), (-1, 0)):
            cv2.putText(img, text, (6 + dx, 18 + 17 * row + dy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(img, text, (6, 18 + 17 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(img)
columns = 4
while len(tiles) % columns:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.concatenate(tiles[i:i + columns], axis=1) for i in range(0, len(tiles), columns)]
cv2.imwrite(out, np.concatenate(rows, axis=0))
print(out, len(picks), "frames")
