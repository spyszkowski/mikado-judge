"""Prototype and simulation for milestone 2: sub-pixel measurement of stick movement.

NOT part of the package and NOT covered by the tests. It is the reference for the measurement
method described in docs/next_steps.md. It renders idealised piles (Gaussian blur, sensor
noise, mat texture, a gain and illumination-gradient change between the two frames), removes
one stick, moves another by a known amount, and measures every stick:

  * sideways shift from 1-D Lucas-Kanade on profiles across the stick, on stretches that no
    other stick crosses, followed by a robust weighted line fit along the stick;
  * the displacement is evaluated only inside the observed stretch and divided by its
    standard error (z); thresholds come from untouched sticks of other piles;
  * shift along the axis from the stick ends and the paint edges.

Not modelled: cast shadows, video compression, camera shake, rolling shutter, a hand in the
frame, lens distortion. Results are an upper bound on what real images allow.

Results of the three shipped runs (seed 3):
  a) 3.6 px/mm, 25 sticks: 92% of sticks measurable, 0 false flags in 960 readings of
     untouched sticks; threshold times fitted error: median 49 um, 90% of sticks <= 114 um.
  b) 3.6 px/mm, 41 sticks: 76% measurable, 0 / 1600 false flags; median 80 um, 90% <= 186 um.
  c) 6.7 px/mm, 41 sticks: 93% measurable, 0 / 960 false flags; median 35 um, 90% <= 81 um.

How to read these numbers (corrected after an independent review, see docs/reviews/):
  * The micrometre figures are the decision threshold times the fitted error on untouched
    sticks. They are NOT measured detection limits. Measured detection in run b at 0.2 mm:
    10 of 15 sideways, 9 of 15 pivot, 11 of 15 along the axis.
  * Sideways pushes of 0.2 mm or more were missed only on sticks with no stretch free of
    crossings. Pivots and slides along the axis were also missed on sticks with 18-32 mm of
    free stretch: a stretch near the pivot says little about the far end.
  * The simulation knows the true geometry and identity of every stick and has no alignment
    step. It tests the measurement of a known stretch, not the judge.
  * Iterating the Lucas-Kanade step alone does not reach shifts larger than a stick is wide:
    a 4 mm push at 2 px/mm reads about 2 mm with a high score. The package (measure.py)
    searches over whole-pixel shifts first.
  * The ratio displacement / fitted error is a score, not a calibrated significance.

Run:  python docs/prototypes/edge_measurement_sim.py a|b|c      (needs numpy, scipy, opencv)
"""
import math
import sys
import time

import cv2
import numpy as np
from scipy.special import ndtr

L_MM, W_MM, TIP_MM = 180.0, 3.0, 23.0   # stick length, width, painted tip

def make_pile(rng, n, S, canvas):
    c = canvas / 2
    return [dict(cx=c + rng.uniform(-25, 25) * S, cy=c + rng.uniform(-25, 25) * S, th=rng.uniform(0, math.pi),
                 tip=float(rng.choice([65.0, 100.0, 135.0, 55.0])), body=rng.uniform(175, 200)) for _ in range(n)]


def render(sticks, S, canvas, table, psf, rng, noise, skip=None, gain=1.0, grad=(0.0, 0.0)):
    img = table.copy(); L, W, TIP = L_MM * S, W_MM * S, TIP_MM * S
    for i, st in enumerate(sticks):                       # list order = z order (later = on top)
        if i == skip: continue
        cs, sn = math.cos(st["th"]), math.sin(st["th"])
        hx = abs(cs) * L / 2 + abs(sn) * W / 2 + 6; hy = abs(sn) * L / 2 + abs(cs) * W / 2 + 6
        x0, x1 = max(0, int(st["cx"] - hx)), min(canvas, int(st["cx"] + hx) + 1)
        y0, y1 = max(0, int(st["cy"] - hy)), min(canvas, int(st["cy"] + hy) + 1)
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        dx, dy = xs - st["cx"], ys - st["cy"]
        s = dx * cs + dy * sn; d = -dx * sn + dy * cs
        alpha = (ndtr((d + W / 2) / psf) - ndtr((d - W / 2) / psf)) * (ndtr((s + L / 2) / psf) - ndtr((s - L / 2) / psf))
        shade = 1.0 - 0.22 * np.clip(2 * d / W, -1, 1) ** 2                      # cylinder shading
        paint = ndtr((np.abs(s) - (L / 2 - TIP)) / psf)                          # painted tips
        val = (st["body"] * (1 - paint) + st["tip"] * paint) * shade
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - alpha) + val * alpha
    yy, xx = np.mgrid[0:canvas, 0:canvas].astype(np.float32) / canvas - 0.5
    img = img * gain + grad[0] * xx + grad[1] * yy
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.float32)


def sample(img, cx, cy, th, s, t):
    cs, sn = math.cos(th), math.sin(th)
    return cv2.remap(img, (cx + s * cs - t * sn).astype(np.float32), (cy + s * sn + t * cs).astype(np.float32),
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def clear_of_others(sticks, i, px, py, S, margin):
    """True where point (px,py) is NOT inside the (dilated) footprint of any other stick of the before-model."""
    ok = np.ones(px.shape, bool); L, W = L_MM * S, W_MM * S
    for j, o in enumerate(sticks):
        if j == i: continue
        cs, sn = math.cos(o["th"]), math.sin(o["th"]); dx, dy = px - o["cx"], py - o["cy"]
        ok &= ~((np.abs(dx * cs + dy * sn) < L / 2 + margin) & (np.abs(-dx * sn + dy * cs) < W / 2 + margin))
    return ok


def lk(Pb, Pa, step, axis):
    Pb = Pb - Pb.mean(axis, keepdims=True); Pa = Pa - Pa.mean(axis, keepdims=True)
    Pa = Pa * (np.sqrt((Pb ** 2).sum(axis, keepdims=True)) / (np.sqrt((Pa ** 2).sum(axis, keepdims=True)) + 1e-9))
    g = 0.5 * (np.gradient(Pb, step, axis=axis) + np.gradient(Pa, step, axis=axis)); e = (g * g).sum(axis)
    return -(g * (Pa - Pb)).sum(axis) / (e + 1e-9), e


def wls_line(s, d, e):
    """Robust weighted LS of d = a + b*s (weights e = gradient energy). Returns coef and its covariance."""
    hub = np.ones_like(d); coef = np.zeros(2)
    for _ in range(8):
        w = e * hub; A = np.stack([np.ones_like(s), s], 1)
        N = A.T @ (A * w[:, None]); coef = np.linalg.solve(N + 1e-12 * np.eye(2), A.T @ (w * d))
        r = d - A @ coef; sig2 = np.median(e * r * r) / 0.4549 + 1e-12
        k = 1.5 * math.sqrt(sig2) / np.sqrt(e + 1e-12); hub = np.where(np.abs(r) <= k, 1.0, k / (np.abs(r) + 1e-12))
    return coef, sig2 * np.linalg.inv(N + 1e-12 * np.eye(2))


def measure(before, after, model, i, S, rng):
    """-> dict(lat_disp px, lat_se px, lat_z, ax_disp px, ax_z, vis)   (nan where unobservable)"""
    L, W, TIP = L_MM * S, W_MM * S, TIP_MM * S; st = model[i]; nan = float("nan")
    cx, cy = st["cx"] + rng.uniform(-1, 1), st["cy"] + rng.uniform(-1, 1); th = st["th"] + math.radians(rng.uniform(-0.15, 0.15))
    cs, sn = math.cos(th), math.sin(th); half = W / 2 + 3.5
    s_vals = np.arange(-L / 2 + 4, L / 2 - 4, 2.0); t_vals = np.arange(-half, half + 1e-6, 0.5)
    valid = clear_of_others(model, i, cx + s_vals * cs, cy + s_vals * sn, S, half + 1.5)
    out = dict(lat_disp=nan, lat_se=nan, lat_z=nan, ax_disp=nan, ax_z=nan, vis=float(valid.mean()))
    if valid.sum() >= 10:
        sv = s_vals[valid]; Sg, Tg = np.meshgrid(sv, t_vals, indexing="ij")
        Pb = sample(before, cx, cy, th, Sg, Tg); a = b = 0.0
        for _ in range(3):
            d, e = lk(Pb, sample(after, cx, cy, th, Sg, Tg + (a + b * Sg)), 0.5, 1)
            (da, db), C = wls_line(sv, d, e); a += da; b += db
        best = (0.0, 1.0, -1.0)
        for s_end in (sv.min(), sv.max()):                 # evaluate only where the stick is actually observed
            disp = abs(a + b * s_end); se = math.sqrt(max(C[0, 0] + 2 * s_end * C[0, 1] + s_end ** 2 * C[1, 1], 1e-12))
            if disp / se > best[2]: best = (disp, se, disp / se)
        out.update(lat_disp=best[0], lat_se=best[1], lat_z=best[2])
    num = den = 0.0                                        # axial: stick ends + paint boundaries
    for e_sign in (+1, -1):
        for feat in (e_sign * L / 2, e_sign * (L / 2 - TIP)):
            sa = feat + np.arange(-9, 9 + 1e-6, 0.5); ta = np.linspace(-W / 4, W / 4, 7); Sg, Tg = np.meshgrid(sa, ta, indexing="ij")
            if not clear_of_others(model, i, cx + Sg * cs - Tg * sn, cy + Sg * sn + Tg * cs, S, 3.0).all(): continue
            d = 0.0; Pb = sample(before, cx, cy, th, Sg, Tg).mean(1)
            for _ in range(3):
                dd, en = lk(Pb, sample(after, cx, cy, th, Sg + d, Tg).mean(1), 0.5, 0); d += float(dd)
            num += float(en) * d; den += float(en)
    if den > 0: out.update(ax_disp=abs(num / den), ax_z=abs(num / den) * math.sqrt(den))
    return out


def experiment(S, psf, noise, n_piles, n_sticks, label, seed=3):
    rng = np.random.default_rng(seed); canvas = int(260 * S); t0 = time.time(); tgt = n_sticks - 1
    deltas = [0.05, 0.1, 0.2, 0.3, 0.5]; null = {0: [], 1: []}; turns = {0: [], 1: []}
    hits = {k: {d: [] for d in deltas} for k in ("lateral", "pivot", "axial")}
    for p in range(n_piles):
        half_id = p % 2                                                        # 0 = calibration piles, 1 = test piles
        table = cv2.GaussianBlur((90 + rng.normal(0, 6, (canvas, canvas))).astype(np.float32), (0, 0), 1.2)
        sticks = make_pile(rng, n_sticks, S, canvas)
        illum = lambda: dict(gain=rng.uniform(0.97, 1.03), grad=(rng.uniform(-4, 4), rng.uniform(-4, 4)))
        before = render(sticks, S, canvas, table, psf, rng, noise)
        for _ in range(8):                                                     # legal turns: only the target vanishes
            after = render(sticks, S, canvas, table, psf, rng, noise, skip=tgt, **illum())
            row = [measure(before, after, sticks, i, S, rng) for i in range(tgt)]
            null[half_id] += row; turns[half_id].append(row)
        if half_id == 1:
            for d_mm in deltas:                                                # faults: target vanishes AND one stick moves
                for kind in hits:
                    for i in rng.choice(tgt, 3, replace=False):
                        moved = [dict(s) for s in sticks]; m = moved[i]; cs, sn = math.cos(m["th"]), math.sin(m["th"]); dpx = d_mm * S
                        if kind == "lateral": m["cx"] += -sn * dpx; m["cy"] += cs * dpx
                        elif kind == "axial": m["cx"] += cs * dpx; m["cy"] += sn * dpx
                        else:
                            Lp = L_MM * S; px, py = m["cx"] - cs * Lp / 2, m["cy"] - sn * Lp / 2; m["th"] += dpx / Lp
                            m["cx"] = px + math.cos(m["th"]) * Lp / 2; m["cy"] = py + math.sin(m["th"]) * Lp / 2
                        after = render(moved, S, canvas, table, psf, rng, noise, skip=tgt, **illum())
                        hits[kind][d_mm].append(measure(before, after, sticks, int(i), S, rng))
    col = lambda rows, k: np.array([r[k] for r in rows], float)
    zl0, za0 = col(null[0], "lat_z"), col(null[0], "ax_z")
    thr_l, thr_a = 1.5 * np.nanmax(zl0), 1.5 * np.nanmax(za0)                  # calibrated on calibration piles only
    flag = lambda r: (r["lat_z"] > thr_l) or (r["ax_z"] > thr_a)               # nan compares False
    n1 = null[1]; ff = sum(flag(r) for r in n1); ft = sum(any(flag(r) for r in row) for row in turns[1])
    lat_ok = ~np.isnan(col(n1, "lat_z")); ax_ok = ~np.isnan(col(n1, "ax_z"))
    mdd = thr_l * col(n1, "lat_se")[lat_ok] / S                                # per-stick minimum detectable lateral movement, mm
    print(f"\n--- {label}: {S} px/mm, {n_sticks} sticks/pile, PSF {psf}px, noise {noise} DN, {n_piles} piles  [{time.time()-t0:.0f}s]")
    print(f"    sticks with a usable edge measurement: {100*lat_ok.mean():.0f}%  (median uncrossed share of a stick: {100*np.median(col(n1,'vis')):.0f}%);"
          f"  with a usable tip/paint-edge measurement: {100*ax_ok.mean():.0f}%")
    print(f"    untouched sticks (test piles): median lateral reading {np.nanmedian(col(n1,'lat_disp')):.3f}px = {np.nanmedian(col(n1,'lat_disp'))/S*1000:.0f} um")
    print(f"    false flags on untouched sticks (test piles): {ff}/{len(n1)} stick-readings, {ft}/{len(turns[1])} legal turns")
    print(f"    smallest lateral movement each stick can reveal: median {np.median(mdd)*1000:.0f} um | 90% of sticks <= {np.percentile(mdd,90)*1000:.0f} um | worst {mdd.max()*1000:.0f} um")
    print(f"    {'true movement':<18}" + "".join(f"{d:>8.2f}mm" for d in deltas))
    for kind in hits:
        print(f"    detected {kind:<9}" + "".join(f"{sum(flag(r) for r in hits[kind][d]):>6d}/{len(hits[kind][d]):<3d}" for d in deltas))
    print(f"    thresholds: lateral z > {thr_l:.1f}, axial z > {thr_a:.1f}")
    for kind in hits:
        for d in deltas:
            for r in hits[kind][d]:
                if not flag(r) and d >= 0.2:
                    print(f"      MISS {kind:<8} {d:.2f}mm: uncrossed share {r['vis']:.2f}, lat_z {r['lat_z']:.1f}, lat_disp {r['lat_disp']:.3f}px, ax_z {r['ax_z']:.1f}, ax_disp {r['ax_disp']:.3f}px")
    v = [(r["lat_disp"] / S, d) for d in deltas for r in hits["lateral"][d] if r["vis"] > 0.4 and not math.isnan(r["lat_disp"])]
    if v: print(f"    accuracy check (lateral moves, sticks >40% visible): measured/true median {np.median([m/d for m,d in v]):.2f}")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "a"
    if which == "a": experiment(3.6, 1.0, 3.0, 10, 25, "1080p framed on a 30 cm field, mid-game pile")
    if which == "b": experiment(3.6, 1.0, 3.0, 10, 41, "1080p framed on a 30 cm field, opening pile")
    if which == "c": experiment(6.7, 1.4, 3.0, 6, 41, "about 4K framed on a 30 cm field, opening pile")
