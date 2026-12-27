"""Full physics: every strut is a two-part body with its own motor, mass, stroke, speed and force limit. No machine learning."""
import os, sys, time, pickle
os.environ["MUJOCO_GL"] = "glfw" if os.name == "nt" else "egl"
import mujoco; from grasp import *
F = lambda v: " ".join(f"{z:.6g}" for z in np.ravel(v)); ARMATURE = dict(S=.05, M=.2, L=.5); COL = dict(S="0.95 0.62 0.25 1", M="0.45 0.75 0.5 1", L="0.42 0.56 0.75 1"); DT = .002
def quat(v):
    v = v/np.linalg.norm(v); q = np.array([1+v[2], -v[1], v[0], 0]); return np.array([0, 1, 0, 0.]) if np.linalg.norm(q) < 1e-6 else q/np.linalg.norm(q)
def xml(g, P, cup, mass, mu=.75):
    r = g.r; grip = r.hand != "truss"; bodies, eq, act = "", "", ""; rob = f'contype="2" conaffinity="0" condim="4" friction="{mu} 0.01 0.001"'; owner = {}
    for n in range(r.n):
        if grip and n in r.palm: continue
        S = SIZES[r.ncls[n]]; kids = ""
        for k, (i, j) in enumerate(r.E):
            if i != n: continue
            Z = SIZES[r.cls[k]]; L = np.linalg.norm(P[j]-P[i]); c = COL[r.cls[k]]
            kids += f'''<body name="h{k}" quat="{F(quat(P[j]-P[i]))}"><joint type="ball" damping="{.002*(Z.mass/.015)}" armature="{1e-5*(Z.mass/.015)}"/>
              <geom type="capsule" fromto="0 0 {S.node_r+Z.rad*.5} 0 0 {.86*Z.lo}" size="{Z.rad}" mass="{.7*Z.mass}" rgba="{c}" {rob}/>
              <body name="r{k}" pos="0 0 {L-Z.lo}"><joint name="s{k}" type="slide" axis="0 0 1" ref="{L-Z.lo}" range="0 {Z.hi-Z.lo}" damping="5" armature="{ARMATURE[r.cls[k]]}"/>
              <geom type="capsule" fromto="0 0 {.3*Z.lo} 0 0 {Z.lo-Z.rad}" size="{.6*Z.rad}" mass="{.3*Z.mass}" rgba="0.85 0.87 0.9 1" {rob}/></body></body>'''
            b2, eq0 = ("palm" if grip and j in r.palm else f"n{j}"), Z.lo; eq += f'<connect body1="r{k}" body2="{b2}" anchor="0 0 {eq0}"/>'
            act += f'<position name="a{k}" joint="s{k}" kp="{Z.kp}" kv="{Z.kp/100}" ctrlrange="0 {Z.hi-Z.lo}" forcerange="{-Z.force} {Z.force}"/>'
        roll = rob.replace('condim="4"', 'condim="6"').replace("0.01 0.001", "0.01 0.01")
        bodies += f'<body name="n{n}" pos="{F(P[n])}"><freejoint/><geom type="sphere" size="{S.node_r}" mass="{S.node_m}" rgba="0.2 0.22 0.27 1" {roll}/>{kids}</body>'
    if grip:
        A = P[r.palm]; m = A.mean(0); ez = np.cross(A[1]-A[0], A[2]-A[0]); ez /= np.linalg.norm(ez); ex = (A[0]-m)/np.linalg.norm(A[0]-m); ey = np.cross(ez, ex); q = np.zeros(4); mujoco.mju_mat2Quat(q, np.array([ex, ey, ez]).T.ravel())
        a = np.degrees(np.pi/2-g.yaw); dark = 'rgba="0.2 0.22 0.27 1"'; jaw = "".join(f'''<body pos="{sg*.07} 0 0"><joint name="j{sg}" type="slide" axis="{-sg} 0 0" range="0 0.055" damping="5" armature="0.02"/>
            <geom type="box" pos="{sg*.006} 0 -0.105" size="0.004 0.012 0.075" mass="0.03" rgba="0.95 0.62 0.25 1" {rob}/><geom type="box" pos="0 0 -0.155" size="0.003 0.014 0.024" mass="0.005" {dark} {rob}/></body>''' for sg in (-1, 1))
        bodies += f'''<body name="palm" pos="{F(m)}" quat="{F(q)}"><freejoint/><geom type="cylinder" size="0.08 0.006" mass="0.06" {dark} {rob}/><body euler="0 0 {a}"><geom type="box" pos="0 0 -0.02" size="0.08 0.014 0.012" mass="0.06" rgba="0.55 0.58 0.65 1" {rob}/>{jaw}</body></body>'''
        eq += '<joint joint1="j1" joint2="j-1"/>'; act += '<position name="jaw" joint="j1" kp="3000" kv="60" ctrlrange="0 0.055" forcerange="-15 15"/>'
    T = g.box; H = g.H; w = 'contype="1" conaffinity="3"'
    legs = "".join(f'<geom type="box" pos="{x} {y} {(H-.03)/2}" size="0.02 0.02 {(H-.03)/2}" rgba="0.3 0.3 0.33 1" contype="0" conaffinity="0"/>' for x in (T[0]+.04, T[1]-.04) for y in (T[2]+.04, T[3]-.04))
    return f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="50" solver="Newton"/><size memory="60M"/>
    <visual><global offwidth="1280" offheight="1280"/><headlight ambient="0.5 0.5 0.55" diffuse="0.5 0.5 0.55" specular="0.1 0.1 0.12"/></visual><default><geom solref="0.004 1"/><equality solref="0.004 1"/></default>
    <asset><texture name="g" type="2d" builtin="checker" rgb1=".17 .19 .24" rgb2=".2 .23 .28" width="512" height="512"/><material name="g" texture="g" texrepeat="12 12"/><texture name="sky" type="skybox" builtin="gradient" rgb1=".24 .28 .34" rgb2=".14 .16 .2" width="256" height="256"/></asset>
    <worldbody><light pos="0 0 3" dir="0.2 0.2 -1" directional="true" castshadow="false" diffuse="0.5 0.5 0.5"/><geom name="floor" type="plane" size="3 3 .1" material="g" {w} friction="0.3"/>
    <geom name="table" type="box" pos="{(T[0]+T[1])/2} 0 {H-.015}" size="{(T[1]-T[0])/2} {T[3]} 0.015" rgba="0.62 0.44 0.28 1" {w} friction="0.35"/>{legs}{bodies}
    <body name="cup" pos="{F(cup+[0, 0, g.tall/2+.0005])}"><freejoint/><geom name="cup" type="cylinder" size="{g.rad} {g.tall/2}" mass="{mass}" rgba="0.95 0.95 0.92 1" {w} condim="4" friction="0.35 0.01 0.001"/><geom type="cylinder" pos="0 0 {g.tall/2}" size="{g.rad-.004} 0.0007" rgba=".32 .19 .1 1" mass="0" contype="0" conaffinity="0"/></body>
    </worldbody><equality>{eq}</equality><actuator>{act}</actuator></mujoco>'''
class World:
    def __init__(s, g, cup, mass=.2, mu=.75):
        s.g, s.r = g, g.r; s.m = m = mujoco.MjModel.from_xml_string(xml(g, g.x, np.asarray(cup, float), mass, mu)); s.d = mujoco.MjData(m); s.log, s.label, s.want, s.press, s.peak = [], "", 0., np.zeros(3), {c: 0. for c in "SML"}
        s.grip = g.r.hand != "truss"; s.live = [k for k in range(len(g.r.E)) if g.r.hi[k] > g.r.lo[k]]; s.aid = np.array([m.actuator(f'a{k}').id for k in s.live]); s.L = s.len(g.x); s.last = s.L.copy(); s.jaw = 0.; s.tick = 0
        s.cls = np.array([g.r.cls[k] for k in s.live]); s.ends = {t: [q for q, k in enumerate(s.live) if g.r.E[k, 1] == t] for t in g.r.tips}; s.set(s.L); mujoco.mj_forward(m, s.d)
    def len(s, x): E = s.r.E[s.live]; return np.linalg.norm(x[E[:, 1]]-x[E[:, 0]], axis=1)
    def set(s, L): s.d.ctrl[s.aid] = np.clip(L, s.r.lo[s.live], s.r.hi[s.live])-s.r.lo[s.live]
    def node(s, n):
        if s.grip and n in s.r.palm: b = s.m.body("palm").id; a = 2*np.pi/3*s.r.palm.index(n); return s.d.xpos[b]+s.d.xmat[b].reshape(3, 3)@[HAND["ra"]*np.cos(a), HAND["ra"]*np.sin(a), 0]
        return s.d.xpos[s.m.body(f"n{n}").id].copy()
    def nodes(s): return np.array([s.node(n) for n in range(s.r.n)])
    def cup(s): b = s.m.body("cup").id; return s.d.xpos[b]-[0, 0, s.g.tall/2]*1, s.d.xmat[b].reshape(3, 3)[:, 2].copy()
    def finger_force(s):
        f, out, cb = np.zeros(6), np.zeros(3), s.m.body("cup").id; ids = [s.m.body(f"n{t}").id for t in s.r.tips]
        for c in range(s.d.ncon):
            b = s.m.geom_bodyid[list(s.d.contact[c].geom)]
            for q, i in enumerate(ids):
                if cb in b and i in b: mujoco.mj_contactForce(s.m, s.d, c, f); out[q] += f[0]
        return out
    def run(s, L, secs):
        """Move all strut lengths to L; finger tips regulate their push on the cup (from motor current on a real robot)."""
        n = max(int(np.ceil(secs/.04)), 1); a = s.L
        for k in range(n):
            cmd = a+(L-a)*(k+1)/n
            if not s.grip:
                s.press = np.clip(s.press+.04*.002*np.clip(s.want-s.finger_force(), -4, 4), 0, .02) if s.want else np.maximum(s.press-.0004, 0); C, _ = s.cup()
                for q, t in enumerate(s.r.tips):
                    p = s.node(t); v = np.append(C[:2]-p[:2], 0); v /= max(np.linalg.norm(v), 1e-6)
                    if s.press[q] > 0:
                        for e in s.ends[t]: u = p-s.node(s.r.E[s.live[e], 0]); cmd[e] += u@v/np.linalg.norm(u)*s.press[q]
            else: s.d.ctrl[-1] = s.jaw
            c0 = s.last
            for z in range(20): s.set(c0+(cmd-c0)*(z+1)/20); mujoco.mj_step(s.m, s.d)
            s.last = cmd; f = np.abs(s.d.actuator_force[s.aid])
            for c in "SML":
                if (s.cls == c).any(): s.peak[c] = max(s.peak[c], f[s.cls == c].max())
            s.tick += 1
            if s.tick % 3 == 0: s.log.append((s.d.qpos.copy(), s.label))
        s.L = L
    def follow(s, path):
        for x in path: L = s.len(x); s.run(L, max((np.abs(L-s.L)/(.9*s.r.speed[s.live])).max(), .04)); s.x = x
    def hold(s, t): s.run(s.L, t)
def pick(hand, dx=0., dy=0., mass=.2, mu=.75, verbose=True, push=6., H=.75, xe=.34, tilt=12., lift=.09, blind=False, sink=.004, zt=.062, plane=1., inset=.013, rad=CUP_R, tall=CUP_H):
    Grasp.sink, Grasp.plane = sink, plane
    g = Grasp(hand, xe=xe, tilt=tilt, H=H, zg=zt if hand == "truss" else .05, rad=rad, tall=tall); c = np.array([xe+.13+dx, dy, H]); way_in = g.park(c+[-.02, 0, .10], back=.28, up=.10, lean=40.); w = World(g, c, mass, mu); t0 = time.time(); R = g.rad+.008; off = np.zeros(3)
    def say(t):
        if verbose: p, z = w.cup(); print(f"{hand} {t:7s} t={w.d.time:5.1f}s plan {g.stat} cup {np.round(1000*(p-c), 1)} tilt {np.degrees(np.arccos(min(z[2], 1))):.1f} deg force {np.round(w.finger_force(), 1) if g.tp else np.round(w.d.actuator_force[-1], 1)} hand off by {np.round(1000*(w.nodes()[g.up].mean(0)-w.x[g.up].mean(0)), 1) if hasattr(w, "x") else 0} mm peak N { {k: round(float(v)) for k, v in w.peak.items()} } wall {time.time()-t0:.0f}s", flush=True)
    see = lambda x: (x[g.up].mean(0)-w.nodes()[g.up].mean(0)) if not blind else np.zeros(3)                       # where the hand should be minus where the camera sees it
    w.label = "Settle"; w.hold(1.); say("start"); w.label = "Swing the arm over the table"
    w.follow(way_in[1:]); x = w.x; w.hold(.5); off = see(x); say("swing")
    cup0 = (*c[:2], H, g.tall, g.rad); w.label = "Lower the open hand around the cup"
    w.follow(g.way(x, c+[-.02, 0, .10]+off, R+.022, 4)); w.follow(g.way(w.x, c+[0, 0, .05]+off, R+.022, 5, cup0)); off = np.clip(see(w.x), -.03, .03)
    w.follow(g.way(w.x, c+off, R+.022, 5, cup0)); w.hold(.5); say("down"); w.label = "Close the fingers until they push with the wanted force"
    if g.tp: w.follow(g.way(w.x, c+off, R-inset, 4, None)); w.want = push; w.hold(4.)
    else: w.jaw = .055; w.hold(2.)
    say("close"); w.label = "Lift"; w.follow(g.way(w.x, c+off+[0, 0, lift], R-inset*bool(g.tp), 8, None, load=(g.up[:3], mass))); say("lift"); w.label = "Hold"; w.hold(3.); say("hold")
    gap = 0.
    for q_, _ in w.log[::12]: w.d.qpos[:] = q_; mujoco.mj_kinematics(w.m, w.d); gap = max(gap, g.ik.bad(w.nodes(), g.r.legs)[1])
    w.d.qpos[:] = w.log[-1][0]; mujoco.mj_forward(w.m, w.d); p, z = w.cup(); ok = bool(p[2]-H > .05 and z[2] > .94); return ok, w, dict(height=float(1000*(p[2]-H)), tilt=float(np.degrees(np.arccos(min(z[2], 1)))), time=float(w.d.time), overlap=float(gap), peak=w.peak)
if __name__ == "__main__":
    hand = sys.argv[1]; kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}; ok, w, info = pick(hand, **kw); print(hand, "SUCCESS" if ok else "FAILED", info); pickle.dump((w.m, w.log), open(f"run_{hand}.pkl", "wb"))
