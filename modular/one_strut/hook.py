"""One strut type, two limbs: spikes slide UNDER the two side handles of a box and carry it from below. No squeezing, no machine learning."""
from phys import *; from box import make
HALF, X0 = np.array([.15, .20, .15]), .48; BAR_Z, BAR_OUT, UP, PSI = .08, .035, np.radians(float(os.environ.get('UP', '15'))), np.radians(float(os.environ.get('PSI', '40')))                         # handle: height over the box centre, distance from the wall; spikes point up by UP and forward by PSI
OVER_X, OVER_Z = float(os.environ.get('OX', '.08')), float(os.environ.get('OZ', '.56'))                                    # where the box rides
IN = .012                                                                                                 # distance of the spike tip from the wall when hooked
class Hook:
    def __init__(s, arms, which, kg=2., mv=.45):
        s.r = r = make(list(arms), which); r.pad = float(os.environ.get('PADR', '.011')); s.ik = IK(r); r.hi = r.hi-.014; r.lo = r.lo+.008; s.dead = [(b, kg/3) for b in r.belly]; s.ik.dead = s.dead; s.ik.min_vol = mv; s.ik.margin = .02; s.x = r.P.copy(); s.side = [-1, 1]; s.body = [i for i in range(r.n) if i not in r.legs]; s.ik.touch = {h["spikes"][0] for h in r.hands}; s.node = [h["tips"][0] for h in r.hands]; s.state = None; s.corr = np.zeros((2, 3))
    def ends(s, x): return np.vstack([s.r.tips(x, h) for h in s.r.hands])
    def goal(s, C, out=0., low=0.):
        """Spike tips and end joints for a box centred at C. out = still that far outside, low = that far under the hooked position."""
        tip, nod = [], []
        for sd, co in zip(s.side, s.corr):
            d = np.array([np.sin(PSI)*np.cos(UP), -sd*np.cos(PSI)*np.cos(UP), np.sin(UP)]); past = (BAR_OUT-IN)/np.cos(PSI); e = np.array([C[0]+np.sin(PSI)*past-out*np.tan(PSI)*.5, C[1]+sd*(HALF[1]+IN+out), C[2]+BAR_Z-.010+np.tan(UP)*past-.003-low])+co; tip.append(e); nod.append(e-SPIKE*d)
        return np.array(tip), np.array(nod)
    def way(s, x, goal, n, planted=None, box=None, box1=None, shift=None, feet=None, load=0., extra=1, w_body=.02):
        r = s.r; planted = planted or r.legs; G, N = goal; a, an = s.ends(x), x[s.node].copy(); x0 = x.copy(); out = []; w = np.full(r.n, w_body); w[s.node] = 12
        if feet: w[list(feet)] = 20
        for q in range(1, n+extra+1):
            u = min(1, q/n); ref = x.copy()
            if shift is not None: ref = x0.copy(); ref[s.body] += np.asarray(shift)*u
            if feet:
                for l, t in feet.items(): ref[l] = x0[l]+(np.asarray(t)-x0[l])*u
            T = a+(G-a)*u; ref[s.node] = an+(N-an)*u; b = None if box is None else np.asarray(box)*(1-u)+np.asarray(box1 if box1 is not None else box)*u; s.ik.obj = None if b is None else ("box", tuple(b), tuple(HALF+[.0, BAR_OUT, 0])); x = s.ik.solve(x, ref, w, planted, [(h, T[q_:q_+1], 20.) for q_, h in enumerate(r.hands)], it=8, load=[(i, load/2) for i in s.node] if load else None); out.append(x)
        s.state = [round(float(1000*max(np.linalg.norm(s.ends(x)-G, axis=1).max(), np.linalg.norm(x[s.node]-N, axis=1).max())), 1)]+s.ik.bad(x)+([round(float(1000*max(np.linalg.norm(x[l]-t) for l, t in feet.items())), 1)] if feet else []); return out
def scene(C, mass):
    b = "".join(f'<geom type="capsule" fromto="-.07 {sd*(HALF[1]+BAR_OUT)} {BAR_Z} .07 {sd*(HALF[1]+BAR_OUT)} {BAR_Z}" size=".006" mass=".01" rgba=".2 .22 .27 1" contype="1" conaffinity="3" condim="4" friction=".6 .005 .001"/>'+"".join(f'<geom type="capsule" fromto="{x} {sd*(HALF[1]-.002)} {BAR_Z} {x} {sd*(HALF[1]+BAR_OUT)} {BAR_Z}" size=".006" mass=".005" rgba=".2 .22 .27 1" contype="1" conaffinity="3"/>' for x in (-.07, .07)) for sd in (-1, 1))
    return f'<body name="box" pos="{C[0]} {C[1]} {C[2]+.0005}"><freejoint/><geom type="box" size="{F(HALF)}" mass="{mass-.04}" rgba="0.36 0.52 0.62 1" contype="1" conaffinity="3" condim="4" friction="0.4 0.01 0.001"/>{b}</body>'
def carry(arms, which=(0, 0), mass=5., steps=3, stride=.07, mu=.75, plan_only=False, verbose=True, slow=1.3, ex=0., ey=0.):
    p = Hook(arms, which); r = p.r; C = np.array([X0, 0, HALF[2]]); states, paths, t0 = [], [], time.time(); far = p.goal(np.array([.22, 0, .30]), out=.26)
    x = p.way(p.x, far, 16, extra=5)[-1]; states.append(("ready", p.state)); w = None if plan_only else World(r, x, scene(C+[ex, ey, 0], mass)                                   # ex, ey = error of the box position the robot does not know about
        , p.dead, mu); cur = [x]; loaded = [False]
    def do(label, path):
        states.append((label, p.state)); cur[0] = path[-1]; paths.extend((label, loaded[0], y) for y in path[1::2])
        if w:
            w.label = label; w.follow(path, None, slow if loaded[0] else 1.)
            real = np.array([w.spikes(h)[0] for h in r.hands]); err = p.ends(w.x)-p.corr-real; p.corr = np.clip(p.corr+.6*err, -.05, .05)          # sag seen at the spikes is added to the next targets
    def say(t):
        if w and verbose: b, M = w.body("box"); print(f"{t:14s} t={w.d.time:5.1f} box {np.round(1000*b)} tilt {np.degrees(np.arccos(min(M[2, 2], 1))):.1f} | load {({w.m.body(k).name: round(float(v)) for k, v in w.push('box').items()})} | hub {np.round(1000*w.nodes()[r.belly].mean(0))} plan {np.round(1000*cur[0][r.belly].mean(0))} motor {w.peak:.0f} N wall {time.time()-t0:.0f}", flush=True)
        if w and loaded[0] and t.startswith(("Bring", "step")) and w.body("box")[0][2] < .3: pickle.dump((w.m, w.log), open(f"drop_{os.getpid()}.pkl", "wb")); print('saved', os.getpid()); raise SystemExit("box dropped")
    if w: w.label = "Same strut, two limbs"; w.hold(1); say("start")
    do("Reach beside the box", p.way(cur[0], p.goal(C, out=.09, low=.05), 9, box=C)); do("Slide the spikes under the handles", p.way(cur[0], p.goal(C, low=.042), 5, box=C)); say("under"); loaded[0] = True; B = C.copy()
    do("Lift from below", p.way(cur[0], p.goal(C), 3, load=mass))
    for lab, T, n in (("Lift from below", (.47, .30), 5), ("Lift from below", (.40, .52), 6), ("Bring it over the body", (.25, .64), 5), ("Bring it over the body", (OVER_X, OVER_Z), 5)): T = np.array([T[0], 0, T[1]]); do(lab, p.way(cur[0], p.goal(T), n, box=B, box1=T, load=mass)); B = T; say(lab[:14])
    up, fw, lab = np.array([0, 0, .015]), np.array([stride, 0, 0]), "Walk with the box"
    def sit(lab):
        """Put all three belly joints flat on the floor: the robot stands on them while it moves its feet."""
        now, flat = cur[0][r.belly], r.P[r.belly]; T = flat-flat.mean(0)+[*now[:, :2].mean(0), 0]; T[:, 2] = NODE_R; n = max(2, int(np.ceil(np.abs(T-now).max()/.025)))
        do(lab, p.way(cur[0], p.goal(B), n, feet=dict(zip(r.belly, T)), load=mass, w_body=.3, extra=2))
    sit("Sit flat before walking")
    for k in range(steps):
        do(lab, p.way(cur[0], p.goal(B), 2, shift=up, load=mass, w_body=3, extra=0)); do(lab, p.way(cur[0], p.goal(B+fw), 4, shift=fw, load=mass, w_body=3, extra=0)); B = B+fw; sit(lab)
        for l in r.legs:
            pl = [i for i in r.legs if i != l]+r.belly; L0 = cur[0][l].copy(); L0[2] = NODE_R
            for T, n in ((L0+[0, 0, .025], 1), (L0+fw+[0, 0, .025], 3), (L0+fw, 1)): do(lab, p.way(cur[0], p.goal(B), n, planted=pl, feet={l: T}, load=mass, w_body=1, extra=0))
        say(f"step {k+1}")
    S = stride*steps
    for T, n in (((.25, .64), 5), ((.40, .52), 5), ((.47, .30), 6), ((.48, .15), 5)): T = np.array([T[0]+S, 0, T[1]]); do("Put it down", p.way(cur[0], p.goal(T), n, box=B, box1=T, load=mass)); B = T
    do("Put it down", p.way(cur[0], p.goal(B, low=.042), 3, box=B)); say("down"); loaded[0] = False; do("Pull the spikes out", p.way(cur[0], p.goal(B, out=.09, low=.05), 5, box=B))
    if w: w.hold(1); say("end")
    bad = [s for s in states if s[1][0] > 6 or s[1][1] > 1 or s[1][2] > 1 or s[1][3] < .3 or (len(s[1]) > 4 and s[1][4] > 6)]
    if verbose: print("plan phases", len(states), "bad ones", bad[:6])
    if not w: return p, states, paths
    hz, bid = [], w.m.body("box").id
    for q_, _ in w.log: w.d.qpos[:] = q_; mujoco.mj_kinematics(w.m, w.d); hz.append(w.d.xpos[bid][2])
    fall = float(-(np.diff(hz)/(w.d.time/len(hz))).min()); high = float(max(hz)-HALF[2]); w.d.qpos[:] = w.log[-1][0]; mujoco.mj_forward(w.m, w.d); b, M = w.body("box")
    ok = b[0]-C[0]-ex > S*.7 and M[2, 2] > .97 and b[2] < HALF[2]+.01 and fall < .25 and high > .3; return bool(ok), w, dict(kg=mass, fastest_drop=round(fall, 2), lifted=round(1000*high), moved=round(1000*float(b[0]-C[0])), side=round(1000*float(b[1])), tilt=round(float(np.degrees(np.arccos(min(M[2, 2], 1))))), time=round(float(w.d.time)), motor=round(float(w.peak)), struts=len(r.E))
def mirror(q):
    out, sw = [], True
    for k in q: out.append({0: 1, 1: 0, 2: 2}[k] if sw else k); sw = sw and k == 2
    return tuple(out)
def limbs(q, z): return dict(arms=[((1,)+q, 0), ((2,)+mirror(q), 0)], which=(z, {0: 1, 1: 0, 2: 2}[z] if all(k == 2 for k in q) else z))
def worst(p, paths, kg):
    """Largest static strut force along the loaded part of the motion."""
    r, W = p.r, p.ik.W.copy(); top, where, n, m = 0, "", r.n, len(r.E); fr = 1-(BAR_OUT-IN)/np.cos(UP)/np.cos(PSI)/SPIKE
    for a, q in p.dead: W[a] += q
    for lab, on, x in paths:
        A = np.zeros((3*n, m+9)); b = np.zeros((n, 3)); b[:, 2] = 9.81*W
        if on:
            for h in r.hands: i, j = h["palm"][0], h["tips"][0]; q = fr*SPIKE/np.linalg.norm(x[j]-x[i]); g = 9.81*kg/2; b[j, 2] += g*(1+q); b[i, 2] -= g*q
        for e, (i, j) in enumerate(r.E): u = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); A[3*i:3*i+3, e] = -u; A[3*j:3*j+3, e] = u
        for q, l in enumerate(r.legs): A[3*l:3*l+3, m+3*q:m+3*q+3] = np.eye(3)
        f = np.abs(np.linalg.lstsq(A, b.ravel(), rcond=None)[0][:m]).max()
        if f > top: top, where = f, lab
    return top, where
