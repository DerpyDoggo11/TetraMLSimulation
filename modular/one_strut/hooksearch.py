import sys; import hook; from hook import *
k, part, of, lim = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); t0 = time.time(); todo = [(q, z, ps, up) for q in ([(1,1,0,1),(1,0,0,1),(1,0,0,2),(0,0,0,2),(2,1,0,2),(2,0,0,1),(0,1,0,0),(0,0,0,0),(0,0,0,1),(2,1,1,0),(1,1,2,0),(1,0,0,0)] if k == 5 else [t+(e,) for t in ((1,1,0,1),(1,0,0,1),(1,0,0,2),(0,0,0,2),(0,0,0,0),(1,0,0,0)) for e in (0,1,2)]) for z in range(3) for ps in (25, 45, 65) for up in (8, 20)]; res = []
for i in np.random.default_rng(1).permutation(len(todo))[part::of]:
    if time.time()-t0 > lim: break
    q, z, ps, up = todo[i]; hook.PSI, hook.UP = np.radians(ps), np.radians(up)
    try: p, st, paths = carry(**limbs(q, z), plan_only=True, verbose=False, steps=1, mass=4.)
    except np.linalg.LinAlgError: continue
    f, lab = worst(p, paths, 4.); miss, s_, v = max(s[1][0] for s in st), max(s[1][1] for s in st), min(s[1][3] for s in st); res.append((f+3*max(miss-4, 0)+20*s_+200*max(0, .3-v), round(float(f)), lab, float(miss), s_, v, todo[i]))
res.sort(key=lambda z: z[0]); print(k, "cells, tried", len(res), "| worst strut N with 4 kg, where, miss mm, stroke mm, volume, limb", *[z[1:] for z in res[:3]], sep="\n  ", flush=True)
