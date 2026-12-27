"""Same strut, other shape: two limbs squeeze a 30 x 40 x 30 cm box, lift it over the body, walk with it and put it down. No machine learning."""
from phys import *; import types
HALF, FLOOR_X, GRIP_Z, PAD = (.15, .20, .15), .48, float(os.environ.get("GZ", ".08")), .012                                    # grip above the centre of gravity: the box hangs level
def make(arms, which=(0, 0)):
    """Limbs without hands: one strut of the last cell runs on as a spike with a rubber pad (a bare ball joint would roll down the wall)."""
    r = Robot.__new__(type("L", (Robot,), dict(hand=lambda s, f, away: s.hands.append(dict(palm=[s.belly[0]]*3))))); Robot.__init__(r, arms, front=0.); r.hands = []; r.pad = PAD
    for ch, z in zip(r.armn, which): k = np.nonzero(r.E[:, 1] == ch[-1])[0][z]; r.sp[k] = SPIKE; r.hands.append(dict(palm=[int(r.E[k, 0])], tips=[ch[-1]], spikes=[int(k)]))
    r.P[:, :2] = r.P[:, :2]@np.array([[.5, -.8660254], [.8660254, .5]]); return r
class Carry:
    def __init__(s, arms=(((1, 1, 0, 0, 2), 0), ((2, 0, 0, 0, 2), 0)), kg=2., mv=.45, which=(0, 0)):
        s.r = r = make(list(arms), which); s.ik = IK(r); r.hi = r.hi-.014; r.lo = r.lo+.008; s.dead = [(b, kg/3) for b in r.belly]; s.ik.dead = s.dead; s.ik.min_vol = mv; s.ik.margin = .02; s.x = r.P.copy(); s.all = [r.armn[0][-1], r.armn[1][-1]]; s.side = [-1, 1]; s.ik.touch = {h["spikes"][0] for h in r.hands}; s.body = [i for i in range(r.n) if i not in r.legs]; s.dx = None; s.state = None; s.g = 0.
    def ends(s, x): return np.vstack([s.r.tips(x, h) for h in s.r.hands])
    def targets(s, C, gap, x=None):
        """End nodes on the two box sides, gap = distance from the wall (negative = squeeze)."""
        s.g = gap
        return np.array([[C[0], C[1]+sd*(HALF[1]+PAD+gap), C[2]+GRIP_Z] for sd in s.side])
    def way(s, x, goal, n, planted=None, box=None, box1=None, shift=None, feet=None, load=0., extra=1, w_body=.02):
        """goal = end node targets; shift = move of the whole body; feet = {leg: target}; box -> box1 = where the box is meanwhile."""
        r = s.r; planted = planted or r.legs; a = s.ends(x); x0 = x.copy(); out = []; w = np.full(r.n, w_body); w[s.all] = .02
        if feet: w[list(feet)] = 20
        for q in range(1, n+extra+1):
            u = min(1, q/n); ref = x.copy()
            if shift is not None: ref = x0.copy(); ref[s.body] += np.asarray(shift)*u
            if feet:
                for l, t in feet.items(): ref[l] = x0[l]+(np.asarray(t)-x0[l])*u
            T = a+(goal-a)*u; b = None if box is None else np.asarray(box)*(1-u)+np.asarray(box1 if box1 is not None else box)*u; s.ik.obj = None if b is None else ("box", tuple(b), (HALF[0], HALF[1]-.003+min(s.g, 0), HALF[2])); x = s.ik.solve(x, ref, w, planted, [(h, T[q:q+1], 20.) for q, h in enumerate(r.hands)], it=8, load=[(i, load/2) for i in s.all] if load else None); out.append(x)
        s.state = [round(float(1000*np.linalg.norm(s.ends(x)-goal, axis=1).max()), 1)]+s.ik.bad(x)+([round(float(1000*max(np.linalg.norm(x[l]-t) for l, t in feet.items())), 1)] if feet else []); return out
def carry(mass=1.5, steps=4, stride=.07, want=20., inset=.006, arms=None, which=(0, 0), slow=1.5, mu=.75, plan_only=False, verbose=True):
    p = Carry(arms, which=which) if arms else Carry(); r = p.r; own = [int(h["spikes"][0]) for h in r.hands]; C = np.array([FLOOR_X, 0, HALF[2]]); states = []; t0 = time.time(); press = np.zeros(2); on = [False]; low = [99., '']; seen = {}; paths = []
    scene = f'<body name="box" pos="{C[0]} {C[1]} {C[2]+.0005}"><freejoint/><geom type="box" size="{F(HALF)}" mass="{mass}" rgba="0.78 0.62 0.42 1" contype="1" conaffinity="3" condim="4" friction="0.4 0.01 0.001"/><geom type="box" size="{HALF[0]+.0005} 0.025 {HALF[2]+.0005}" mass="0" rgba="0.9 0.85 0.7 1" contype="0" conaffinity="0"/></body>'
    side0 = np.array([[C[0]*.45, sd*.50, .42] for sd in p.side]); x = p.way(p.x, side0, 16, extra=4)[-1]; states.append(("ready", p.state)); w = None if plan_only else World(r, x, scene, p.dead, mu); cur = [x]
    def grip(w):
        if not on[0]: press[:] = np.sign(press)*np.maximum(np.abs(press)-.0006, 0)
        else:
            f = w.push("box")
            for q, n in enumerate(p.all): press[q] = np.clip(press[q]+.04*.0015*np.clip(want-f.get(int(w.rid[own[q]]), 0), -12, 12), -.03, .05)
        if on[0]:
            ff = [f.get(int(w.rid[k]), 0) for k in own]
            if w.label != "Squeeze" and min(ff) < low[0]: low[:] = [round(float(min(ff)), 1), w.label]
            for k, v in f.items():
                if k not in (int(w.rid[own[0]]), int(w.rid[own[1]]), 0): seen[w.m.body(k).name] = max(seen.get(w.m.body(k).name, 0), round(float(v)))
        X = w.nodes(); M = w.body("box")[1][:, 1]; d = np.zeros((r.n, 3))
        for q, n in enumerate(p.all): d[n] = -p.side[q]*press[q]*M
        D = X[r.E[:, 1]]-X[r.E[:, 0]]; return ((d[r.E[:, 1]]-d[r.E[:, 0]])*D).sum(1)/np.linalg.norm(D, axis=1)
    def do(label, path):
        states.append((label, p.state)); cur[0] = path[-1]; paths.extend((label, on[0], y) for y in path[1::2])
        if w: w.label = label; w.follow(path, grip, slow if on[0] else 1.)
    def say(t):
        if w and verbose: b, M = w.body("box"); print(f"{t:14s} t={w.d.time:5.1f} box {np.round(1000*b)} tilt {np.degrees(np.arccos(min(M[2, 2], 1))):.1f} | push {[round(float(w.push('box').get(int(w.rid[k]), 0))) for k in own]} press {np.round(1000*press)} | hub {np.round(1000*w.nodes()[r.belly].mean(0))} plan hub {np.round(1000*cur[0][r.belly].mean(0))} motor {w.peak:.0f} N wall {time.time()-t0:.0f} | weakest grip {low} other contacts {seen}", flush=True); low[:] = [99., '']; seen.clear()
        if w and t.startswith(('Bring', 'step')) and w.body('box')[0][2] < .2: raise SystemExit('box dropped')
    if w: w.label = "Two limbs, one strut type"; w.hold(1); say("start")
    do("Reach around the box", p.way(cur[0], p.targets(C, .06), 8, box=C)); do("Reach around the box", p.way(cur[0], p.targets(C, .003), 4)); on[0] = True; press[:] = 0; do("Squeeze", p.way(cur[0], p.targets(C, -inset), 6))
    if w: w.hold(3, grip); say("squeezed")
    B = C.copy(); g = -inset
    for lab, T, n in (("Lift", (.47, 0, .30), 5), ("Lift", (.40, 0, .52), 6), ("Bring it over the body", (.25, 0, .64), 5), ("Bring it over the body", (.08, 0, .66), 5)): T = np.array(T); do(lab, p.way(cur[0], p.targets(T, g), n, box=B, box1=T, load=mass)); B = T; say(lab[:14])
    if w: w.hold(.5, grip)
    up = np.array([0, 0, .015]); fw = np.array([stride, 0, 0]); lab = "Walk with the box"
    for k in range(steps):
        x = cur[0]; rel = p.targets(B, g); do(lab, p.way(x, rel, 2, shift=up, load=mass, w_body=3, extra=0)); do(lab, p.way(cur[0], rel+fw, 4, shift=fw, load=mass, w_body=3, extra=0)); B = B+fw; dz = np.array([0, 0, NODE_R-cur[0][r.belly][:, 2].mean()]); do(lab, p.way(cur[0], p.targets(B, g), 2, shift=dz, load=mass, w_body=3, extra=1))
        for l in r.legs:
            pl = [i for i in r.legs if i != l]+r.belly; L0 = cur[0][l].copy(); L0[2] = NODE_R
            for T, n in ((L0+[0, 0, .025], 1), (L0+fw+[0, 0, .025], 3), (L0+fw, 1)): do(lab, p.way(cur[0], p.targets(B, g), n, planted=pl, feet={l: T}, load=mass, w_body=1, extra=0))
        say(f"step {k+1}")
    S = stride*steps
    for T, n in (((.25, 0, .64), 5), ((.40, 0, .52), 5), ((.47, 0, .30), 6), ((.48, 0, HALF[2]+.002), 5)): T = np.array(T)+[S, 0, 0]; do("Put it down", p.way(cur[0], p.targets(T, g), n, box=B, box1=T, load=mass)); B = T      # reverse of the lift
    B3 = B; say("down")
    if w: w.hold(.5, grip)
    on[0] = False; do("Let go", p.way(cur[0], p.targets(B3, .06), 5)); 
    if w: w.hold(1.5, grip); say("end")
    bad = [s for s in states if s[1][0] > 5 or s[1][1] > 1 or s[1][2] > 1 or s[1][3] < .3 or (len(s[1]) > 4 and s[1][4] > 5)]; verbose and print("plan phases", len(states), "bad ones", bad[:8])
    if not w: return p, states, paths
    hz, bid = [], w.m.body("box").id
    for q_, _ in w.log: w.d.qpos[:] = q_; mujoco.mj_kinematics(w.m, w.d); hz.append(w.d.xpos[bid][2])
    fall = float(-(np.diff(hz)/(w.d.time/len(hz))).min()); high = float(max(hz)-HALF[2]); w.d.qpos[:] = w.log[-1][0]; mujoco.mj_forward(w.m, w.d)
    b, M = w.body("box"); ok = b[0]-C[0] > stride*steps*.7 and M[2, 2] > .97 and b[2] < HALF[2]+.01 and fall < .25 and high > .3; return bool(ok), w, dict(fastest_drop=round(fall, 2), lifted=round(1000*high), moved=round(1000*float(b[0]-C[0])), side=round(1000*float(b[1])), tilt=round(float(np.degrees(np.arccos(min(M[2, 2], 1))))), time=round(float(w.d.time)), motor=round(float(w.peak)), struts=len(r.E))
if __name__ == "__main__":
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}; kw = {k: (int(v) if k in ("steps", "plan_only") else v) for k, v in kw.items()}; z = carry(**kw)
    if z and not kw.get('plan_only'): print("SUCCESS" if z[0] else "FAILED", kw, z[2]); pickle.dump((z[1].m, z[1].log), open("box.pkl", "wb"))
