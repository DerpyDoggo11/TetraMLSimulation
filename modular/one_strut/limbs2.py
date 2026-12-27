"""Rank limbs on the REAL box motion: misses, and the worst strut force with 20 N squeeze per side and half the box each."""
import sys, time; from box import *
def mirror(q):
    out, sw = [], True
    for k in q: out.append({0: 1, 1: 0, 2: 2}[k] if sw else k); sw = sw and k == 2
    return tuple(out)
def mz(q, z):
    """Which strut of the last cell is the mirror image of strut z."""
    sw = all(k == 2 for k in q[:-1]) if len(q) > 1 else True; sw = all(k == 2 for k in q); return {0: 1, 1: 0, 2: 2}[z] if sw else z
def worst(p, paths, N=20., kg=1.5):
    r, W = p.r, p.ik.W.copy(); top = 0; where = ""; n, m = r.n, len(r.E)
    for a, q in p.dead: W[a] += q
    for lab, on, x in paths:
        A = np.zeros((3*n, m+9)); b = np.zeros((n, 3)); b[:, 2] = 9.81*W
        if on:
            for h, sd in zip(r.hands, p.side): i, j = h["palm"][0], h["tips"][0]; q = SPIKE/np.linalg.norm(x[j]-x[i]); F_ = np.array([0, sd*N, -9.81*kg/2]); b[j] -= F_*(1+q); b[i] += F_*q
        for e, (i, j) in enumerate(r.E): u = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); A[3*i:3*i+3, e] = -u; A[3*j:3*j+3, e] = u
        for q, l in enumerate(r.legs if "Walk" not in lab else r.legs): A[3*l:3*l+3, m+3*q:m+3*q+3] = np.eye(3)
        f = np.abs(np.linalg.lstsq(A, b.ravel(), rcond=None)[0][:m]).max()
        if f > top: top, where = f, lab
    return top, where
if __name__ == "__main__":
    k, part, of, lim = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); t0 = time.time(); todo = [(q, z) for q in itertools.product((0, 1, 2), repeat=k-1) for z in range(3)]; res = []
    for i in np.random.default_rng(0).permutation(len(todo))[part::of]:
        if time.time()-t0 > lim: break
        q, z = todo[i]
        try: p, st, paths = carry(plan_only=True, verbose=False, steps=1, arms=[((1,)+q, 0), ((2,)+mirror(q), 0)], which=(z, mz(q, z)))
        except np.linalg.LinAlgError: continue
        f, lab = worst(p, paths); miss = max(s[1][0] for s in st); s_ = max(s[1][1] for s in st); v = min(s[1][3] for s in st); res.append((f+3*miss+20*s_+200*max(0, .3-v), round(float(f)), lab, float(miss), s_, v, q, z))
    res.sort(key=lambda z: z[0]); print(k, "cells tried", len(res), "| worst strut N, where, miss mm, stroke mm, volume, limb", *[z[1:] for z in res[:3]], sep="\n  ", flush=True)
