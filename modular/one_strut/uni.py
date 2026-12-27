"""One strut for everything: 180-360 mm. Body, legs, arms and hands are the same part. Planner with real limits, no machine learning."""
import numpy as np, itertools
from kitbase import apex, closest
LO, HI, RAD, MASS, NODE_R, NODE_M, FORCE, SPEED, KP = .18, .36, .009, .08, .012, .015, 120., .02, 1e5            # two-stage strut; mass, force and speed are ASSUMED
SPIKE, NOM = .09, .26; Q0 = np.array([.15, .15, .15, .08, .15])                                                 # hand: palm radius, ring radius, palm-ring, finger radius, ring-finger
def hand_local(q):
    """Palm, ring, finger nodes and spike ends in the hand frame. Spike ends at z = 0, palm above."""
    A, D, Z, P, H = q[:5]; t = np.radians([0, 120, 240]); c = lambda r, o, z: np.stack([r*np.cos(t+o), r*np.sin(t+o), 0*t+z], 1); p, f = c(A, 0, H+Z), c(P, 0, 0); s = f+SPIKE*(f-p)/np.linalg.norm(f-p, axis=1)[:, None]
    X = np.vstack([p, c(D, np.pi/3, H), f, s]); X[:, 2] -= s[0, 2]; return X
def rot(axis, up=None):
    """Hand frame: z = axis (from finger tips back to the palm), x towards `up`."""
    z = np.asarray(axis, float); z = z/np.linalg.norm(z); x = np.asarray(up, float); x = x-z*(x@z); x /= np.linalg.norm(x); return np.array([x, np.cross(z, x), z]).T
class Robot:
    def __init__(s, arms, front=None):
        """arms = list of (face choices, last face). First choice: 0 top face, 1-3 upper side faces; then 0-2."""
        s.P, s.E, s.cells, s.spike, s.hands = [], [], [], [], []; L = NOM; a = lambda o, z: [np.array([L/3**.5*np.cos(t), L/3**.5*np.sin(t), z]) for t in np.radians([o, o+120, o+240])]
        A = [s.node(p) for p in a(0, 0)]; B = [s.node(p) for p in a(60, L*np.sqrt(2/3))]; s.belly, s.top = A, B
        for t in (A, B):
            for q in range(3): s.strut(t[q], t[(q+1) % 3])
        for q in range(3): s.strut(A[q], B[q]); s.strut(A[(q+1) % 3], B[q])
        s.cells += [(*A, b) for b in B]; c = np.mean(s.P, 0); s.legs = [s.grow((A[q], A[(q+1) % 3], B[q]), c) for q in range(3)]; up = [(B[2], B[0], A[0]), (B[0], B[1], A[1]), (B[1], B[2], A[2])]; s.armn = []
        for seq, last in arms:
            f = tuple(B) if seq[0] == 0 else up[seq[0]-1]; n = s.grow(f, c); chain = [n]
            for k in list(seq[1:])+[None]:
                j = last if k is None else k; away = s.P[f[j]]; f = (*[x for i, x in enumerate(f) if i != j], n)
                if k is not None: n = s.grow(f, away); chain.append(n)
            s.armn.append(chain); s.hand(f, away)
        s.P, s.E = np.array(s.P), np.array(s.E); s.n = len(s.P); m = len(s.E); s.lo, s.hi, s.rad, s.nr = np.full(m, LO), np.full(m, HI), np.full(m, RAD), np.full(s.n, NODE_R); s.sp = np.zeros(m); s.sp[s.spike] = SPIKE
        s.P[:, :2] -= s.P[A, :2].mean(0); h = np.mean([s.P[x["palm"]].mean(0) for x in s.hands], 0); a = -np.arctan2(h[1], h[0]) if front is None else front; R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); s.P = s.P@R.T; s.P[:, 2] += NODE_R-s.P[A, 2].min()
    def node(s, p): s.P.append(np.asarray(p, float)); return len(s.P)-1
    def strut(s, i, j): s.E.append((i, j))
    def grow(s, f, away):
        n = s.node(apex(*(s.P[q] for q in f), away, NOM))
        for q in f: s.strut(q, n)
        s.cells.append((n, *f)); return n
    def hand(s, f, away):
        F = np.array([s.P[q] for q in f]); m = F.mean(0); nn = np.cross(F[1]-F[0], F[2]-F[0]); nn /= np.linalg.norm(nn); nn *= -np.sign(nn@(away-m)); p = list(f)
        if np.cross(F[1]-F[0], F[2]-F[0])@nn > 0: p = [f[0], f[2], f[1]]
        R = rot(-nn, s.P[p[0]]-m); X = hand_local(Q0); X = (X-[0, 0, X[0, 2]])@R.T+m; g = [s.node(x) for x in X[3:6]]; t = [s.node(x) for x in X[6:9]]; b = len(s.E)
        for q in range(3): s.strut(g[q], g[(q+1) % 3]); s.strut(p[q], g[q]); s.strut(p[(q+1) % 3], g[q])
        for q in range(3):
            s.spike.append(len(s.E)); s.strut(p[q], t[q])
            for z in (g[q-1], g[q]): s.strut(z, t[q])
            s.cells.append((t[q], p[q], g[q-1], g[q]))
        s.cells += [(*p, z) for z in g]; s.hands.append(dict(palm=p, ring=g, tips=t, spikes=s.spike[-3:], nodes=p+g+t))
    def tips(s, x, h): p, t = x[h["palm"]], x[h["tips"]]; return t+SPIKE*(t-p)/np.linalg.norm(t-p, axis=1)[:, None]
class IK:
    reg, margin = .1, .03
    def __init__(s, r):
        s.r = r; E = r.E; k = [(a, b) for a in range(len(E)) for b in range(a) if not set(E[a]) & set(E[b])]; s.pa, s.pb = np.array(k).T; s.gap = 2*RAD+.003; s.W = np.full(r.n, NODE_M); np.add.at(s.W, E[:, 0], MASS/2); np.add.at(s.W, E[:, 1], MASS/2)
        s.cid = np.array(r.cells); s.cv = np.array([np.linalg.det(r.P[list(c[1:])]-r.P[c[0]]) for c in r.cells]); s.table, s.obj, s.min_vol = None, None, .3; s.touch = set(); s.dead = []; s.contact = []
    def solve(s, P, ref, w, planted, tips=(), it=8, load=None):
        """Closest legal pose to `ref` (node weights w) and to spike targets tips = [(hand, (3,3) points, weight)]. Limits: stroke, strut clearance, floor, table, object, balance, flat or inverted cells."""
        n = len(P); w = np.broadcast_to(np.asarray(w, float).reshape(n, -1), (n, 3)); planted = list(planted); hull = None
        if len(planted) >= 3:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(P[planted, :2]).equations
        W = s.W.copy()
        for node, kg in s.dead+list(load or []): W[node] += kg
        idx = np.array([3*i+q for i in planted for q in range(3)], int); free = np.ones(3*n, bool); free[idx] = False
        def soft(x):
            e = [(w*(x-ref)).ravel(), s.reg*(x-P).ravel()]+[wt*(s.r.tips(x, h)-g).ravel() for h, g, wt in tips]; return sum(q@q for q in e)
        x = P.copy(); J, g = s.limits(x, W, hull, planted); c = soft(x)+(np.maximum(g, 0)**2).sum()
        for _ in range(it):
            H = np.diag((w**2+s.reg**2).ravel()+1e-4); b = (w**2*(x-ref)+s.reg**2*(x-P)).ravel()
            for h, goal, wt in tips:
                for q in range(len(h["tips"])):
                    p, t = h["palm"][q], h["tips"][q]; k = SPIKE/np.linalg.norm(x[t]-x[p]); e = wt**2*(s.r.tips(x, h)[q]-goal[q]); I = np.arange(3)
                    for (u, cu) in ((t, 1+k), (p, -k)):
                        b[3*u:3*u+3] += cu*e
                        for (v, cv) in ((t, 1+k), (p, -k)): H[3*u+I, 3*v+I] += wt**2*cu*cv
            H, bf, K = H[np.ix_(free, free)], b[free], J[:, free]; act = g > 0
            for _ in range(12):
                Ka = K[act]; dx = np.linalg.solve(H+Ka.T@Ka, -(bf+Ka.T@g[act])); new = g+K@dx > 0
                if (new == act).all(): break
                act = new
            full = np.zeros(3*n); full[free] = dx; full = full.reshape(n, 3)*min(1, .06/max(np.abs(dx).max(), 1e-9)); a = 1.
            for _ in range(6):
                y = x+a*full; J2, g2 = s.limits(y, W, hull, planted); c2 = soft(y)+(np.maximum(g2, 0)**2).sum()
                if c2 < c: break
                a *= .4
            else: break
            gain = (c-c2)/max(c, 1e-12); x, J, g, c = y, J2, g2, c2
            if gain < 1e-4: break
        return x
    def limits(s, x, W, hull, planted):
        r, E, n = s.r, s.r.E, len(x); Js, gs = [], []; m_ = len(E)
        def add(wt, g, terms):
            if len(g) == 0: return
            R = np.zeros((len(g), 3*n)); k = np.arange(len(g))
            for node, v in terms:
                for q in range(3): np.add.at(R, (k, 3*node+q), v[:, q])
            Js.append(wt*R); gs.append(wt*g)
        A, B = x[E[:, 0]], x[E[:, 1]]; D = B-A; L = np.linalg.norm(D, axis=1); u = D/L[:, None]; ext = 1+r.sp/L; Bx = A+D*ext[:, None]; add(200, L-r.hi+.002, [(E[:, 0], -u), (E[:, 1], u)]); add(200, r.lo+.002-L, [(E[:, 0], u), (E[:, 1], -u)])
        f = np.array([i for i in range(n) if i not in planted and x[i, 2] < .15], int); add(100, r.nr[f]-x[f, 2], [(f, np.tile([0, 0, -1.], (len(f), 1)))])
        if hull is not None: M = W/W.sum(); com = (x[:, :2]*M[:, None]).sum(0); Js.append(150*np.array([np.outer(M, [a, b, 0]).ravel() for a, b, _ in hull])); gs.append(150*(hull[:, :2]@com+hull[:, 2]+s.margin))
        a, b = s.pa, s.pb; S1, T1 = closest(A[a], Bx[a], A[b], Bx[b]); S_, T_ = (S1*ext[a])[:, None], (T1*ext[b])[:, None]; dv = A[a]+D[a]*S_-A[b]-D[b]*T_; ds = np.linalg.norm(dv, axis=1); q = np.nonzero(ds < s.gap+.04)[0]; h = dv[q]/np.maximum(ds[q], 1e-6)[:, None]
        add(60, s.gap-ds[q], [(E[a[q], 0], -(1-S_[q])*h), (E[a[q], 1], -S_[q]*h), (E[b[q], 0], (1-T_[q])*h), (E[b[q], 1], T_[q]*h)])
        tt = np.linspace(0, 1, 15)[None]*ext[:, None]; pt = A[:, None]+D[:, None]*tt[..., None]; k = np.arange(m_); pad = np.full((m_, 1), RAD+.006); pad = np.where(tt > 1.03, .007, pad)
        def push(v_all, N_all, wt, near_d):                                                          # v_all (m, samples) depth, N_all outward direction
            q = v_all.argmax(1); v = v_all[k, q]; near = np.nonzero(v > -near_d)[0]; t = tt[near, q[near]][:, None]; N = N_all[near, q[near]]; add(wt, v[near], [(E[near, 0], -(1-t)*N), (E[near, 1], -t*N)])
        if s.table is not None:                                                                       # solid block from x0 on, up to height z1
            x0, z1 = s.table; d1, d2 = pt[..., 0]-x0+pad, z1-pt[..., 2]+pad; push(np.minimum(d1, d2), np.where((d1 < d2)[..., None], [-1., 0, 0], [0, 0, 1.]), 80, .05)
        if s.obj is not None:
            if s.obj[0] == "cyl":
                _, C, R, tall = s.obj; v_ = pt[..., :2]-np.array(C[:2]); dd = np.linalg.norm(v_, axis=-1); pr = R-dd; pz = C[2]+tall-pt[..., 2]; N = np.where((pr < pz)[..., None], np.concatenate([v_/np.maximum(dd, 1e-6)[..., None], 0*dd[..., None]], -1), [0, 0, 1.]); v = np.minimum(pr, pz)
            else:
                _, C, half = s.obj; e = pt-np.array(C); dep = np.array(half)-np.abs(e); ax = dep.argmin(-1); v = dep.min(-1); N = np.eye(3)[ax]*np.sign(np.take_along_axis(e, ax[..., None], -1))
            extra = 0.
            if s.contact:                                                                             # struts lean away from the wall except right at the contact joints
                near_ = np.min([np.linalg.norm(pt-x[q], axis=-1) for q in s.contact], 0); extra = np.clip(near_/.07, 0, 1)*.018; extra[np.isin(E, s.contact).all(1)] = 0
            v = v+pad-.003+extra; hand = np.isin(k, list(s.touch))[:, None]; v = np.where(hand & (tt > .75*ext[:, None]), -1, v); push(v, N, 80, .04)
        c = s.cid; M = x[c[:, 1:]]-x[c[:, 0]][:, None]; vv = np.linalg.det(M)/s.cv; G = np.stack([np.cross(M[:, 1], M[:, 2]), np.cross(M[:, 2], M[:, 0]), np.cross(M[:, 0], M[:, 1])], 1)/s.cv[:, None, None]; sc = 1.2*(np.abs(s.cv)**(1/3))[:, None]
        add(1., (s.min_vol-vv)*sc[:, 0], [(c[:, z+1], -G[:, z]*sc) for z in range(3)]+[(c[:, 0], G.sum(1)*sc)]); return np.vstack(Js), np.concatenate(gs)
    def bad(s, x):
        r, E = s.r, s.r.E; A, D = x[E[:, 0]], x[E[:, 1]]-x[E[:, 0]]; L = np.linalg.norm(D, axis=1); Bx = A+D*(1+r.sp/L)[:, None]; a, b = s.pa, s.pb; S, T = closest(A[a], Bx[a], A[b], Bx[b]); ds = np.linalg.norm(A[a]+(Bx-A)[a]*S[:, None]-A[b]-(Bx-A)[b]*T[:, None], axis=1); c = s.cid
        return [round(float(v), 2) for v in (1000*max((L-r.hi).max(), (r.lo-L).max(), 0), 1000*max(2*RAD-ds.min(), 0), (np.linalg.det(x[c[:, 1:]]-x[c[:, 0]][:, None])/s.cv).min())]
_shape = {}
def grip_shape(R, above):
    """Sturdy open and closed hand for a round object of radius R that rises `above` over the contact, close to the hand's natural shape."""
    if (R, above) in _shape: return _shape[R, above]
    import span as S; S.COND = .33; Q = S.span(LO, HI/LO, SPIKE, RAD, NODE_R, tall=above/.6, full=True); c = Q[:, 5]
    def best(S_, base):
        A, D, Z, P, H = S_[:, :5].T; flat = np.minimum((P-D/2+(A-D/2)*H/Z)*Z/np.hypot(Z, A-D/2), .8*Z); L = np.stack([A*3**.5, D*3**.5, np.sqrt(A*A+D*D-A*D+Z*Z), np.sqrt((A-P)**2+(H+Z)**2), np.sqrt(D*D+P*P-D*P+H*H)]); mar = np.minimum(L-LO, HI-L).min(0); return S_[np.argmax(1.5*np.minimum(flat, .12)+2*np.minimum(mar, .02)-(mar < .008)-.5*np.abs(S_[:, :5]-base).sum(1))]
    cl = best(Q[(c > max(R-.004, -.002)) & (c < R+.004)], Q0); op = best(Q[(c > R+.02) & (c < R+.05)], cl[:5]); _shape[R, above] = (op, cl); return op, cl
