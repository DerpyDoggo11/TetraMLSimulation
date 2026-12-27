"""Truss construction kit: three strut sizes, shapes grown face by face, inverse kinematics with real limits (no JAX, no ML)."""
import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class Size:
    lo: float; hi: float; rad: float; mass: float; node_r: float; node_m: float; force: float; speed: float; kp: float
# S = today's N20 strut. L: length and mass like Columbia's Truss Link (28-43 cm, 280 g). M in between. M/L force and speed are ASSUMED.
SIZES = dict(S=Size(.105, .160, .006, .015, .008, .006, 40, .010, 4e4),
             M=Size(.180, .275, .009, .060, .012, .015, 120, .015, 1e5),
             L=Size(.300, .460, .014, .280, .022, .050, 300, .020, 2e5))
NOM = {k: .81 * v.hi for k, v in SIZES.items()}

def apex(A, B, C, away, L):
    u = np.linalg.solve(np.array([2*(B-A), 2*(C-A), np.cross(B-A, C-A)]), [B@B-A@A, C@C-A@A, np.cross(B-A, C-A)@A])
    n = np.cross(B-A, C-A); n /= np.linalg.norm(n); n *= -np.sign(n @ (away-u)) or 1.
    return u + n*np.sqrt(max(L*L-(u-A)@(u-A), 1e-6))

class Robot:
    def __init__(s): s.P, s.E, s.cls, s.ncls, s.cells, s.fixed = [], [], [], [], [], {}
    def node(s, p, c): s.P.append(np.asarray(p, float)); s.ncls.append(c); return len(s.P)-1
    def strut(s, i, j, c): s.E.append((i, j)); s.cls.append(c)
    def grow(s, face, away, c):
        """One new node on three old ones = 3 motors."""
        n = s.node(apex(*(s.P[q] for q in face), away, NOM[c]), c)
        for q in face: s.strut(q, n, c)
        s.cells.append((n, *face)); return n
    def done(s):
        s.P = np.array(s.P); s.E = np.array(s.E); s.n = len(s.P); g = lambda f: np.array([getattr(SIZES[c], f) for c in s.cls])
        s.lo, s.hi, s.rad, s.mass, s.speed = (g(f) for f in ("lo", "hi", "rad", "mass", "speed"))
        for k, L in s.fixed.items(): s.lo[k] = s.hi[k] = L
        s.nr = np.array([SIZES[c].node_r for c in s.ncls]); return s

def antiprism(r1, r2, dz, ang=0.):
    a = lambda r, o, z: [np.array([r*np.cos(t+ang), r*np.sin(t+ang), z]) for t in np.radians([o, o+120, o+240])]
    return a(r1, 0, 0), a(r2, 60, dz)

HAND = dict(ra=.075, rd=.0895, dz=.070, h=.080)          # palm ring a-c, finger ring d-f below it, tips below that
def hand_points(centre, yaw, rho, ring=True):
    """World points (a, b, c, d, e, f, t1, t2, t3) of a hand that points straight down with its finger tips at `centre`."""
    H = HAND; out = []
    for r, o, z in ((H["ra"], 0, H["dz"]+H["h"]), (H["rd"], 60, H["h"]), (rho, 0, 0)):
        out += [np.asarray(centre)+[r*np.cos(t), r*np.sin(t), z] for t in np.radians([o, o+120, o+240])+yaw]
    return np.array(out)

def build(arm, wrist, hand="truss"):
    """arm = list of face choices (first: 0 top face, 1-3 upper side faces; then 0-2 = which new face of the last cell). wrist = face for the hand."""
    r = Robot(); L = NOM["L"]; lo, hi = antiprism(L/np.sqrt(3), L/np.sqrt(3), L*np.sqrt(2/3))
    a = [r.node(p, "L") for p in lo]; b = [r.node(p, "L") for p in hi]
    for t in (a, b):
        for q in range(3): r.strut(t[q], t[(q+1) % 3], "L")
    for q in range(3): r.strut(a[q], b[q], "L"); r.strut(a[(q+1) % 3], b[q], "L")
    r.cells += [(*a, b[0]), (*a, b[1]), (*a, b[2])]; c = np.mean(r.P, 0)
    r.legs = [r.grow((a[q], a[(q+1) % 3], b[q]), c, "L") for q in range(3)]; r.belly, r.top = a, b
    up = [(b[2], b[0], a[0]), (b[0], b[1], a[1]), (b[1], b[2], a[2])]; f, away = (tuple(b) if arm[0] == 0 else up[arm[0]-1]), c
    n = r.grow(f, away, "L"); r.arm = [n]
    for q in list(arm[1:]) + [None]:
        k = wrist if q is None else q; new = [x for i, x in enumerate(f) if i != k]; away = r.P[f[k]]; f = (*new, n)
        if q is not None: n = r.grow(f, away, "L"); r.arm.append(n)
    A = np.array([r.P[q] for q in f]); m = A.mean(0); nn = np.cross(A[1]-A[0], A[2]-A[0]); nn /= np.linalg.norm(nn); nn *= -np.sign(nn @ (away-m))
    ex = (A[0]+A[1])/2-m; ex /= np.linalg.norm(ex); ey = np.cross(nn, ex); s = 1. if ey @ (A[1]-m) > 0 else -1.   # palm corners sit between the arm corners
    ring = [(0, 1), (1, 2), (2, 0)] if s > 0 else [(0, 1), (0, 2), (2, 1)]
    w = np.sqrt(max((.82*SIZES["M"].hi)**2-.17**2, .01)); pts = hand_points((0, 0, 0), 0, .06); H = HAND["dz"]+HAND["h"]
    R = np.array([ex, -np.cross(-nn, ex)*-1, -nn]).T; R[:, 1] = np.cross(-nn, ex); org = m + nn*(w+H)
    W = org + pts @ R.T; r.palm = [r.node(W[q], "S") for q in range(3)]
    for q in range(3):                                                                 # each palm corner to its two nearest arm corners, 6 struts = 6 degrees of freedom
        d = np.linalg.norm(A-W[q], axis=1); near = np.argsort(d)[:2]
        for z in sorted(near): r.strut(f[z], r.palm[q], "M")
    r.wface = f
    r.cells += [(*r.palm, z) for z in f]+[(*f, z) for z in r.palm]                         # the wrist may not fold through itself
    for q in range(3):
        r.strut(r.palm[q], r.palm[(q+1) % 3], "S")
        if hand != "truss": r.fixed[len(r.E)-1] = HAND["ra"]*np.sqrt(3)
    r.ring = r.tips = []
    if hand == "truss":
        r.ring = [r.node(W[3+q], "S") for q in range(3)]; r.tips = [r.node(W[6+q], "S") for q in range(3)]; p, g, t = r.palm, r.ring, r.tips
        for q in range(3): r.strut(g[q], g[(q+1) % 3], "S"); r.strut(p[q], g[q], "S"); r.strut(p[(q+1) % 3], g[q], "S")
        for q in range(3):                                                             # finger q hangs under palm corner q, between ring nodes q-1 and q
            for z in (p[q], g[q-1], g[q]): r.strut(z, t[q], "S")
            r.cells.append((t[q], p[q], g[q-1], g[q]))
    r.hand = hand; r.done(); P = r.P; P -= np.append(P[r.belly].mean(0)[:2], 0); tilt = P[r.palm].mean(0); a = -np.arctan2(tilt[1], tilt[0]) if np.hypot(*tilt[:2]) > .05 else 0
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]); r.P = P @ Rz.T; r.P[:, 2] += r.nr[0]-r.P[r.belly, 2].min(); r.low = float(r.P[:, 2].min()); return r

def closest(p1, q1, p2, q2):
    a, b, r_ = q1-p1, q2-p2, p1-p2; A, E, F = (a*a).sum(-1), (b*b).sum(-1), (b*r_).sum(-1); B, C = (a*b).sum(-1), (a*r_).sum(-1)
    s = np.clip((B*F-C*E)/np.maximum(A*E-B*B, 1e-9), 0, 1); t = np.clip((B*s+F)/E, 0, 1); return np.clip((B*t-C)/A, 0, 1), t

class IK:
    def __init__(s, r, base=None):
        s.r = r; k = [(a, b) for a in range(len(r.E)) for b in range(a) if not set(r.E[a]) & set(r.E[b])]; s.pa, s.pb = np.array(k).T; s.gap = r.rad[s.pa]+r.rad[s.pb]+.003
        s.W = np.array([SIZES[c].node_m for c in r.ncls]); np.add.at(s.W, r.E[:, 0], r.mass/2); np.add.at(s.W, r.E[:, 1], r.mass/2)
        P = r.P; s.cells = [(c, np.linalg.det(P[list(c[1:])]-P[c[0]])) for c in r.cells]; s.table = s.cup = None; s.cid = np.array([c for c, v in s.cells]); s.cv = np.array([v for c, v in s.cells]); s.reg = .1
    def solve(s, P, ref, w, planted, it=6, load=None):
        """Closest legal pose to `ref`, node weights w. Limits: stroke, strut clearance, floor, table, cup, balance, no cell inside out.
        Every step solves the linearised problem with the limits it would run into (active set), then a line search checks the real error."""
        n = len(P); w = np.broadcast_to(np.asarray(w, float).reshape(n, -1), (n, 3)); planted = list(planted); hull = None
        if len(planted) >= 3:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(P[planted, :2]).equations
        W = s.W.copy()
        if load: W[load[0]] += load[1]/len(load[0])
        d = (w**2+s.reg**2).ravel(); idx = np.array([3*i+q for i in planted for q in range(3)], int); d[idx] += 300.**2; free = np.ones(3*n, bool); free[idx] = False
        soft = lambda x: ((w*(x-ref))**2).sum()+s.reg**2*((x-P)**2).sum()
        x = P.copy(); J, g = s.limits(x, W, hull, planted); c = soft(x)+(np.maximum(g, 0)**2).sum()
        for _ in range(it):
            b = (w**2*(x-ref)+s.reg**2*(x-P)).ravel()[free]; D = d[free]; K = J[:, free]; act = g > 0
            for _ in range(12):
                Ka = K[act]; dx = np.linalg.solve(np.diag(D+1e-4)+Ka.T@Ka, -(b+Ka.T@g[act])); new = g+K@dx > 0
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
        s.cost = c; return x
    def limits(s, x, W, hull, planted):
        """All limits near the current pose as rows: value g > 0 means broken, J its slope. Weights turn metres into comparable numbers."""
        r, E, n = s.r, s.r.E, len(x); Js, gs = [], []
        def add(wt, g, terms):                                                         # terms: (node index array, (k,3) slope)
            if len(g) == 0: return
            R = np.zeros((len(g), 3*n)); k = np.arange(len(g))
            for node, v in terms:
                for q in range(3): np.add.at(R, (k, 3*node+q), v[:, q])
            Js.append(wt*R); gs.append(wt*g)
        D = x[E[:, 1]]-x[E[:, 0]]; L = np.linalg.norm(D, axis=1); u = D/L[:, None]; m = .001*(r.hi > r.lo); add(200, L-r.hi+m, [(E[:, 0], -u), (E[:, 1], u)]); add(200, r.lo+m-L, [(E[:, 0], u), (E[:, 1], -u)])
        f = np.array([i for i in range(n) if i not in planted and x[i, 2] < .15], int); add(100, r.nr[f]-x[f, 2], [(f, np.tile([0, 0, -1.], (len(f), 1)))])
        if hull is not None:
            M = W/W.sum(); com = (x[:, :2]*M[:, None]).sum(0); Js.append(150*np.array([np.outer(M, [a, b, 0]).ravel() for a, b, _ in hull])); gs.append(150*(hull[:, :2]@com+hull[:, 2]+.03))
        a, b = E[s.pa], E[s.pb]; S1, T1 = closest(x[a[:, 0]], x[a[:, 1]], x[b[:, 0]], x[b[:, 1]]); S_, T_ = S1[:, None], T1[:, None]
        dv = x[a[:, 0]]*(1-S_)+x[a[:, 1]]*S_-x[b[:, 0]]*(1-T_)-x[b[:, 1]]*T_; ds = np.linalg.norm(dv, axis=1); q = np.nonzero(ds < s.gap+.04)[0]; h = dv[q]/np.maximum(ds[q], 1e-6)[:, None]
        add(60, s.gap[q]-ds[q], [(a[q, 0], -(1-S_[q])*h), (a[q, 1], -S_[q]*h), (b[q, 0], (1-T_[q])*h), (b[q, 1], T_[q]*h)])
        tt = np.linspace(0, 1, 13); pt = x[E[:, 0]][:, None]*(1-tt)[None, :, None]+x[E[:, 1]][:, None]*tt[None, :, None]; pad = (r.rad+.006)[:, None]; k = np.arange(len(E))
        if s.table is not None:
            T = s.table; dep = np.stack([pt[..., 0]-T[0]+pad, pt[..., 2]-T[4]+pad, T[5]-pt[..., 2]+pad], -1); side = dep.argmin(-1); inside = dep.min(-1); q = inside.argmax(1); v = inside[k, q]; near = np.nonzero(v > -.05)[0]
            N = np.array([[1, 0, 0], [0, 0, 1], [0, 0, -1.]])[side[k, q]][near]; t = tt[q[near]][:, None]; add(80, v[near], [(E[near, 0], (1-t)*N), (E[near, 1], t*N)])
        if s.cup is not None:
            C = s.cup; v_ = pt[..., :2]-np.array(C[:2]); dd = np.linalg.norm(v_, axis=-1); pr = C[4]+r.rad[:, None]+.001-dd; pz = C[2]+C[3]+.004+r.rad[:, None]-pt[..., 2]; pen = np.minimum(pr, pz)
            tip = np.isin(E[:, 1], r.tips); pen[tip, 12:] = -1; q = pen.argmax(1); v = pen[k, q]; near = np.nonzero(v > -.04)[0]; t = tt[q[near]][:, None]; rd = v_[near, q[near]]/np.maximum(dd[near, q[near]], 1e-6)[:, None]
            N = np.where((pr[near, q[near]] < pz[near, q[near]])[:, None], np.hstack([-rd, 0*rd[:, :1]]), [0, 0, -1.]); add(80, v[near], [(E[near, 0], (1-t)*N), (E[near, 1], t*N)])
        c = s.cid; M = x[c[:, 1:]]-x[c[:, 0]][:, None]; vv = np.linalg.det(M)/s.cv; G = np.stack([np.cross(M[:, 1], M[:, 2]), np.cross(M[:, 2], M[:, 0]), np.cross(M[:, 0], M[:, 1])], 1)/s.cv[:, None, None]
        sc = 1.2*np.abs(s.cv)**(1/3); sc = sc[:, None]; R = [(c[:, z+1], -G[:, z]*sc) for z in range(3)]+[(c[:, 0], G.sum(1)*sc)]; add(1., (.3-vv)*sc[:, 0], R)
        return np.vstack(Js), np.concatenate(gs)
    def bad(s, x, planted):
        """Largest violation of the hard limits: stroke mm, strut overlap mm, smallest cell volume."""
        r, E = s.r, s.r.E; L = np.linalg.norm(x[E[:, 1]]-x[E[:, 0]], axis=1); a, b = E[s.pa], E[s.pb]; u, t = closest(x[a[:, 0]], x[a[:, 1]], x[b[:, 0]], x[b[:, 1]])
        ds = np.linalg.norm(x[a[:, 0]]*(1-u)[:, None]+x[a[:, 1]]*u[:, None]-x[b[:, 0]]*(1-t)[:, None]-x[b[:, 1]]*t[:, None], axis=1)
        return 1000*max((L-r.hi).max(), (r.lo-L).max(), 0), 1000*max((s.gap-.003-ds).max(), 0), min(np.linalg.det(x[list(c[1:])]-x[c[0]])/v for c, v in s.cells)

def pose(r, centre, tilt, yaw, rho=.06, H=HAND):
    """Targets for the hand nodes: finger tips around `centre`, hand axis leaning `tilt` degrees back towards the robot."""
    g = hand_points((0, 0, 0), yaw, rho); t = np.radians(tilt); R = np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]])
    return np.asarray(centre)+(g if r.tips else g[:3])@R.T
def hand_nodes(r): return r.palm+r.ring+r.tips

CUP_R, CUP_H = .035, .09
def tip_ring(c, radius, phi): return np.array([[c[0]+radius*np.cos(a), c[1]+radius*np.sin(a), c[2]] for a in phi+np.radians([0, 120, 240])])
def clash(r, x, C):
    """Deepest strut inside the cup, mm (finger tips excluded)."""
    tt = np.linspace(0, 1, 41); E = r.E; pt = x[E[:, 0]][:, None]*(1-tt)[None, :, None]+x[E[:, 1]][:, None]*tt[None, :, None]; dd = np.linalg.norm(pt[..., :2]-np.array(C[:2]), axis=-1)
    pen = np.where((pt[..., 2] > C[2]) & (pt[..., 2] < C[2]+C[3]), C[4]+r.rad[:, None]-dd, -1); f = np.isin(E[:, 1], r.tips); pen[f, 37:] = -1; return 1000*max(pen.max(), 0)
def tips3(c, bottom, side=.043, near=.043, phi=78., zs=.070, zn=.030):
    """Finger targets on an upright cup: finger 0 near side (towards the robot), 1 and 2 on the flanks, slightly past the middle."""
    p = np.radians(phi); X = lambda x, y, z: np.array([c[0]+x, c[1]+y, bottom+z]); return np.array([X(-near, 0, zn), X(side*np.cos(p), -side*np.sin(p), zs), X(side*np.cos(p), side*np.sin(p), zs)])
