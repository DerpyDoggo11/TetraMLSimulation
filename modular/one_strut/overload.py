"""Static strut force per phase of the walking cycle, with the real support feet. Which phase overloads the motors?"""
import sys; import hook; from hook import *
q, z, ps, up = eval(sys.argv[1]); hook.PSI, hook.UP = np.radians(ps), np.radians(up); p, st, paths = carry(**limbs(q, z), plan_only=True, verbose=False, steps=1, mass=3.); r = p.r; W = p.ik.W.copy(); n, m = r.n, len(r.E)
for a, k in p.dead: W[a] += k
for h in r.hands: W[h["tips"][0]] += 1.5
for i, (lab, on, x) in enumerate(paths):
    if lab[:4] not in ("Walk", "Sit "): continue
    sup = [l for l in r.legs+r.belly if x[l, 2] < NODE_R+.002]; A = np.zeros((3*n, m+3*len(sup))); b = np.zeros((n, 3)); b[:, 2] = 9.81*W
    for e, (a, c) in enumerate(r.E): u = (x[c]-x[a])/np.linalg.norm(x[c]-x[a]); A[3*a:3*a+3, e] = -u; A[3*c:3*c+3, e] = u
    for k, l in enumerate(sup): A[3*l:3*l+3, m+3*k:m+3*k+3] = np.eye(3)
    f = np.linalg.lstsq(A, b.ravel(), rcond=None)[0]; t = np.argsort(-np.abs(f[:m]))[:3]; com = (x*W[:, None]).sum(0)/W.sum(); print(i, lab[:8], "supports", sup, "vertical", np.round(f[m:].reshape(-1, 3)[:, 2]), "worst struts", [(r.E[k].tolist(), round(float(f[k]))) for k in t], "com", com.round(3), "hub x", round(float(x[r.belly, 0].mean()), 3))

walk = [s for s in st if s[0][:4] in ("Walk", "Sit ")]; tops = []
for i, (lab, on, x) in enumerate(paths):
    if lab[:4] == "Walk": tops.append(sum(x[l, 2] < NODE_R+.002 for l in r.legs+r.belly))
print("RESULT", sys.argv[1], "OX", hook.OVER_X, "OZ", hook.OVER_Z, "| worst walking miss mm", max(s[1][0] for s in walk), "feet/belly miss", max(s[1][4] for s in walk if len(s[1]) > 4), "stroke", max(s[1][1] for s in walk), "| all phases miss", max(s[1][0] for s in st), "| fewest supports", min(tops), "| worst force", [round(v) if i == 0 else v for i, v in enumerate(worst(p, paths, 3.))])
