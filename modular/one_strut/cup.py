"""One robot made of one strut type picks a cup from a 75 cm table. No machine learning."""
from phys import *
ARM = ((0, 0, 0, 0, 0, 0, 0, 1, 0, 0), 1); H, XE = .75, .32
def turn(t, y): t = np.radians(t); return np.array([[np.cos(t), 0, -np.sin(t)], [0, 1, 0], [np.sin(t), 0, np.cos(t)]])@np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
class Plan:
    def __init__(s, arm=ARM, tilt=15., R=.035, tall=.09, grab=.055, kg=2.):
        s.r = r = Robot([arm]); s.ik = IK(r); s.dead = [(b, kg/3) for b in r.belly]; s.ik.dead = s.dead; s.h = h = r.hands[0]; s.op, s.cl = grip_shape(R, tall-grab); s.R, s.tall, s.grab, s.tilt = R, tall, grab, tilt; s.w = np.full(r.n, .02); s.x = r.P.copy(); s.ik.touch = set(h["spikes"]); s.ik.min_vol = .6
        P = s.x[h["palm"]]; m = P.mean(0); ax = np.cross(P[1]-P[0], P[2]-P[0]); ax /= np.linalg.norm(ax); s.t0 = np.degrees(np.arctan2(-ax[0], ax[2])) % 360; s.y0 = min(np.radians(range(0, 360, 5)), key=lambda y: np.linalg.norm(turn(s.t0, y)[:, 0]-(P[0]-m)/np.linalg.norm(P[0]-m)))
        s.y1 = min(np.radians(range(0, 360, 60)), key=lambda y: abs((y-s.y0+np.pi) % (2*np.pi)-np.pi)); s.c0 = m-ax*hand_local(Q0)[0, 2]
    def swing(s, c, n=20):
        x, dy, hn, w = s.x, (s.y1-s.y0+np.pi) % (2*np.pi)-np.pi, s.h["nodes"], s.w.copy(); w[hn] = 3; out = []
        for q in range(1, n+1): u = q/n; X = hand_local(Q0+(s.op[:5]-Q0)*u)@turn(s.t0+(s.tilt-s.t0)*min(1, 1.15*u), s.y0+dy*u).T+s.c0+(c-s.c0)*u; ref = x.copy(); ref[hn] = X[:9]; x = s.ik.solve(x, ref, w, s.r.legs, it=6); out.append(x)
        return out
    def way(s, x, c, shape, n, cup=None, tilt=None, soft=.3, extra=2, load=None):
        r, h, hn = s.r, s.h, s.h["nodes"]; X = hand_local(shape)@turn(s.tilt if tilt is None else tilt, s.y1).T+c; s.ik.table = (XE, H); s.ik.obj = None if cup is None else ("cyl", cup, s.R, s.tall); a, ta, w, out = x[hn].copy(), r.tips(x, h), s.w.copy(), []; w[hn] = soft
        for q in range(1, n+extra+1): u = min(1, q/n); ref = x.copy(); ref[hn] = a+(X[:9]-a)*u; x = s.ik.solve(x, ref, w, r.legs, [(h, ta+(X[9:]-ta)*u, 20.)], it=8, load=load); out.append(x)
        s.miss = round(float(1000*np.linalg.norm(r.tips(x, h)-X[9:], axis=1).max()), 1); s.state = [s.miss]+s.ik.bad(x); return out
    def park(s, c, n=14):
        """Plan backwards: from the pose above the cup, pull the arm back clear of the table."""
        x = s.swing(c)[-1]; x = s.way(x, c, s.op, 3)[-1]; st = [s.state]; path = [x]
        for q in range(1, n+1): u = q/n; path.append(s.way(path[-1], c+[-.24*u, 0, .06*np.sin(u*np.pi/2)], s.op, 1, tilt=s.tilt+30*u, soft=1., extra=0)[-1]); st.append(s.state)
        s.path_state = np.max([q[:3] for q in st], 0).tolist()+[min(q[3] for q in st)]; return path[::-1]
def cup_scene(c, R, tall, mass):
    T = f'<geom name="table" type="box" pos="{XE+.3} 0 {H-.015}" size="0.3 0.4 0.015" rgba="0.62 0.44 0.28 1" contype="1" conaffinity="3" friction="0.35"/>'+"".join(f'<geom type="box" pos="{XE+x} {y} {(H-.03)/2}" size="0.02 0.02 {(H-.03)/2}" rgba="0.3 0.3 0.33 1" contype="1" conaffinity="3"/>' for x in (.56,) for y in (-.36, .36))
    return T+f'<body name="cup" pos="{c[0]} {c[1]} {H+tall/2+.0005}"><freejoint/><geom type="cylinder" size="{R} {tall/2}" mass="{mass}" rgba="0.95 0.95 0.92 1" contype="1" conaffinity="3" condim="4" friction="0.35 0.01 0.001"/><geom type="cylinder" pos="0 0 {tall/2}" size="{R-.004} 0.0007" rgba=".32 .19 .1 1" mass="0" contype="0" conaffinity="0"/></body>'
def pick(dx=0., dy=0., mass=.2, mu=.75, verbose=True, want=5., inset=.008, lift=.12, R=.035, tall=.09, tilt=15.):
    p = Plan(R=R, tall=tall, tilt=tilt); r, h = p.r, p.h; c0 = np.array([XE+.12+dx, dy, H]); c = c0+[0, 0, p.grab]; path = p.park(c+[-.02, 0, .13]); w = World(r, path[0], cup_scene(c0, R, tall, mass), p.dead, mu); t0 = time.time()
    def say(t):
        if verbose: b, M = w.body("cup"); S = w.spikes(h); print(f"{t:6s} t={w.d.time:5.1f} plan {p.state if t != 'start' else p.path_state} cup {np.round(1000*(b-c0-[0, 0, tall/2]), 1)} tilt {np.degrees(np.arccos(min(M[2, 2], 1))):.1f} | spikes off cup axis {np.round(1000*np.linalg.norm((S-b)[:, :2], axis=1))} height {np.round(1000*(S[:, 2]-H))} | push {[round(float(v), 1) for v in w.push('cup').values()]} motor {w.peak:.0f} N wall {time.time()-t0:.0f}", flush=True)
    press = np.zeros(3)
    def grip(w):
        """Each finger pushes with `want` newtons: shift its spike towards the cup axis by changing its three struts."""
        f = w.push("cup"); b, _ = w.body("cup"); S = w.spikes(h); X = w.nodes(); out = np.zeros(len(r.E))
        for q in range(3):
            press[q] = np.clip(press[q]+.04*.003*np.clip(want-f.get(int(w.rid[h["spikes"][q]]), 0), -5, 5), 0, .03); v = np.append((b-S[q])[:2], 0); v /= max(np.linalg.norm(v), 1e-6); t = h["tips"][q]
            for k in np.nonzero(r.E[:, 1] == t)[0]: u = X[t]-X[r.E[k, 0]]; out[k] = u@v/np.linalg.norm(u)*press[q]*.75
        return out
    w.label = "Stand"; w.hold(1); say("start"); w.label = "Swing the arm over the table"; w.follow(path[1:]); w.hold(.5); say("above"); see = lambda: np.clip((r.tips(w.x, h)-w.spikes(h)).mean(0), -.05, .05); off = see(); w.label = "Lower the open hand around the cup"
    w.follow(p.way(w.x, c+[0, 0, .07]+off, p.op, 5, (c0[0], c0[1], H))); w.hold(.3); off = see(); w.follow(p.way(w.x, c+off, p.op, 5, (c0[0], c0[1], H))); w.hold(.3); off = off+0*see(); say("down"); w.label = "Close until the fingers push"
    cl = p.cl.copy(); w.follow(p.way(w.x, c+off, cl, 5, None)); w.hold(3, grip); say("close"); w.label = "Lift"; w.follow(p.way(w.x, c+off+[0, 0, lift], cl, 8, None, load=[(q, mass/3) for q in h["palm"]]), grip); say("lift"); w.label = "Hold"; w.hold(3, grip); say("hold")
    b, M = w.body("cup"); up = b[2]-tall/2-H; tl = np.degrees(np.arccos(min(M[2, 2], 1))); return bool(up > .06 and tl < 20), w, dict(height=round(1000*float(up)), tilt=round(float(tl)), time=round(float(w.d.time)), motor=round(float(w.peak)), struts=len(r.E), kg=round(float(p.ik.W.sum()+2), 1))
if __name__ == "__main__":
    kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}; ok, w, i = pick(**kw); print("SUCCESS" if ok else "FAILED", kw, i); pickle.dump((w.m, w.log), open("cup.pkl", "wb"))
