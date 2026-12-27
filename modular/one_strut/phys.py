"""Full physics for any robot from uni.py: each strut has its own motor, mass, stroke, speed and force limit."""
import os, sys, time, pickle; os.environ["MUJOCO_GL"] = "glfw" if os.name == "nt" else "egl"
import mujoco; from uni import *
F = lambda v: " ".join(f"{z:.6g}" for z in np.ravel(v)); DT = .001
SUB = int(round(.04/DT))
def quat(v): v = v/np.linalg.norm(v); q = np.array([1+v[2], -v[1], v[0], 0]); return np.array([0, 1, 0, 0.]) if np.linalg.norm(q) < 1e-6 else q/np.linalg.norm(q)
def xml(r, P, scene, dead=(), mu=.75, tint=None):
    rob = f'contype="2" conaffinity="0" condim="4" friction="{mu} 0.01 0.001"'; bodies = eq = act = ""; dd = dict(dead); _ = 0
    for n in range(r.n):
        kids = ""
        for k, (i, j) in enumerate(r.E):
            if i != n: continue
            L = np.linalg.norm(P[j]-P[i]); c = "0.95 0.62 0.25 1" if (j in {q for h in r.hands for q in h.get("ring", [])+h["tips"] if "ring" in h}) else "0.42 0.56 0.75 1"
            sp = f'<geom type="capsule" fromto="0 0 {LO} 0 0 {LO+SPIKE-.004}" size="0.004" mass="0.006" rgba="0.2 0.22 0.27 1" {rob}/>'+(f'<geom type="sphere" pos="0 0 {LO+SPIKE}" size="{r.pad}" mass="0.004" rgba="0.8 0.25 0.2 1" {rob}/>' if getattr(r, "pad", 0) else "") if r.sp[k] else ""
            kids += f'''<body name="h{k}" quat="{F(quat(P[j]-P[i]))}"><joint type="ball" damping="0.01" armature="5e-5" frictionloss="{.25 if r.sp[k] else .05}"/><geom type="capsule" fromto="0 0 {NODE_R} 0 0 {.9*LO}" size="{RAD}" mass="{.7*MASS}" rgba="{c}" {rob}/>
              <body name="r{k}" pos="0 0 {L-LO}"><joint name="s{k}" type="slide" axis="0 0 1" ref="{L-LO}" range="0 {HI-LO}" damping="5" armature="0.2"/><geom type="capsule" fromto="0 0 {.05*LO} 0 0 {LO-RAD}" size="{.6*RAD}" mass="{.3*MASS}" rgba="0.85 0.87 0.9 1" {rob}/>{sp}</body></body>'''
            eq += f'<connect body1="r{k}" body2="n{j}" anchor="0 0 {LO}"/>'; act += f'<position name="a{k}" joint="s{k}" kp="{KP}" kv="{KP/100}" ctrlrange="0 {HI-LO}" forcerange="{-FORCE} {FORCE}"/>'
        roll = rob.replace('condim="4"', 'condim="6"').replace("0.01 0.001", "0.01 0.01"); bat = f'<geom type="box" size="0.03 0.03 0.02" pos="0 0 0.03" mass="{dd[n]}" rgba="0.25 0.27 0.3 1" contype="0" conaffinity="0"/>' if n in dd else ""
        bodies += f'<body name="n{n}" pos="{F(P[n])}"><freejoint/><geom type="sphere" size="{NODE_R}" mass="{NODE_M}" rgba="0.2 0.22 0.27 1" {roll}/>{bat}{kids}</body>'
    return f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10" iterations="50" solver="Newton" noslip_iterations="6"/><size memory="80M"/><visual><global offwidth="1280" offheight="1280"/><headlight ambient="0.5 0.5 0.55" diffuse="0.5 0.5 0.55" specular="0.1 0.1 0.12"/></visual><default><geom solref="0.003 1" solimp="0.95 0.99 0.001"/><equality solref="0.002 1" solimp="0.95 0.99 0.001"/></default>
    <asset><texture name="g" type="2d" builtin="checker" rgb1=".17 .19 .24" rgb2=".2 .23 .28" width="512" height="512"/><material name="g" texture="g" texrepeat="12 12"/><texture name="sky" type="skybox" builtin="gradient" rgb1=".24 .28 .34" rgb2=".14 .16 .2" width="256" height="256"/></asset>
    <worldbody><light pos="0 0 3" dir="0.2 0.2 -1" directional="true" castshadow="false" diffuse="0.5 0.5 0.5"/><geom name="floor" type="plane" size="3 3 .1" material="g" contype="1" conaffinity="3" friction="0.3"/>{bodies}{scene}</worldbody><equality>{eq}</equality><actuator>{act}</actuator></mujoco>'''
class World:
    def __init__(s, r, P, scene, dead=(), mu=.75):
        s.r, s.x = r, P.copy(); s.m = m = mujoco.MjModel.from_xml_string(xml(r, P, scene, dead, mu)); s.d = mujoco.MjData(m); s.aid = np.array([m.actuator(f"a{k}").id for k in range(len(r.E))]); s.nid = np.array([m.body(f"n{i}").id for i in range(r.n)]); s.rid = np.array([m.body(f"r{k}").id for k in range(len(r.E))])
        s.L = s.len(P); s.cmd = s.L.copy(); s.log, s.label, s.peak, s.tick, s.press = [], "", 0., 0, {}; s.d.ctrl[s.aid] = s.L-LO; mujoco.mj_forward(m, s.d)
    def len(s, x): return np.linalg.norm(x[s.r.E[:, 1]]-x[s.r.E[:, 0]], axis=1)
    def nodes(s): return s.d.xpos[s.nid].copy()
    def spikes(s, h): return np.array([s.d.xpos[s.rid[k]]+s.d.xmat[s.rid[k]].reshape(3, 3)@[0, 0, LO+SPIKE] for k in h["spikes"]])
    def body(s, name): b = s.m.body(name).id; return s.d.xpos[b].copy(), s.d.xmat[b].reshape(3, 3).copy()
    def push(s, name):
        """Normal force on object `name` from each robot body."""
        f, out, ob = np.zeros(6), {}, s.m.body(name).id
        for c in range(s.d.ncon):
            b = s.m.geom_bodyid[list(s.d.contact[c].geom)]
            if ob in b: o = int(b[0] if b[1] == ob else b[1]); mujoco.mj_contactForce(s.m, s.d, c, f); out[o] = out.get(o, 0)+f[0]
        return out
    def run(s, L, secs, force=None):
        """All struts move to length L in step. force(world) may add small length corrections (grip force control)."""
        n = max(int(np.ceil(secs/.04)), 1); a = s.L
        for k in range(n):
            cmd = a+(L-a)*(k+1)/n
            if force: cmd = cmd+force(s)
            for z in range(SUB): s.d.ctrl[s.aid] = np.clip(s.cmd+(cmd-s.cmd)*(z+1)/SUB, LO, HI)-LO; mujoco.mj_step(s.m, s.d)
            s.cmd = cmd; s.peak = max(s.peak, np.abs(s.d.actuator_force[s.aid]).max()); s.tick += 1
            if s.tick % 2 == 0: s.log.append((s.d.qpos.astype(np.float32), s.label))
        s.L = L
    def follow(s, path, force=None, slow=1.):
        for x in path: L = s.len(x); s.run(L, max(np.abs(L-s.L).max()/(.9*SPEED)*slow, .04), force); s.x = x
    def hold(s, t, force=None): s.run(s.L, t, force)
