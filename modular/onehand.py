"""One hand, 21 identical struts (180-274 mm), 90 mm passive spikes. Same hand picks up a thin peg, a cup and a bucket. Palm hangs on a hoist."""
import os, sys, pickle; os.environ["MUJOCO_GL"] = "glfw" if os.name == "nt" else "egl"
import numpy as np, mujoco; from span import span
LO, RATIO, BEAK, RAD, NODE = .18, float(os.environ.get('RATIO', '1.52')), float(os.environ.get("BEAK", ".09")), .009, .012; HI = LO*RATIO; MAXF, SPEED, MASS = float(os.environ.get("MAXF", "60")), .015, .06; DT = .001
OBJ = dict(peg=(.005, .10, .02), cup=(.035, .09, .2), bucket=(.14, .22, 3.), can=(.10, .16, 1.))
OFF = .004
F = lambda v: " ".join(f"{z:.6g}" for z in np.ravel(v))
def cyl(r, a, z): return np.array([r*np.cos(a), r*np.sin(a), z])
def nodes(q):
    """q = palm radius, ring radius, palm-ring height, finger node radius, ring height, contact radius, contact height. Finger nodes at z=0."""
    A, D, Z, P, H = q[:5]; t = np.radians([0, 120, 240]); return np.array([cyl(A, a, H+Z) for a in t]+[cyl(D, a+np.pi/3, H) for a in t]+[cyl(P, a, 0) for a in t])
E = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]+[(q, 3+q) for q in range(3)]+[((q+1) % 3, 3+q) for q in range(3)]+[(q, 6+q) for q in range(3)]+[(3+q, 6+q) for q in range(3)]+[(3+(q-1) % 3, 6+q) for q in range(3)]
lens = lambda P: np.array([np.linalg.norm(P[j]-P[i]) for i, j in E])
def shapes(R, tall):
    """Open and closed hand with the same palm: smallest change between them, far from the stroke limits."""
    Q = span(LO, RATIO, BEAK, RAD, NODE, tall=tall, full=True); key = Q[:, 0]; best = None
    for ra in np.unique(key):
        S_ = Q[key == ra]; c = S_[:, 5]; op, cl = S_[(c > R+.012) & (c < R+.05)], S_[(c > max(R-.030, -.002)) & (c < max(R-.012, .0008))]
        if len(op) == 0 or len(cl) == 0: continue
        def good(S_, k):                                                                  # sturdy = finger node far from the plane of its three base nodes, strokes away from their ends
            A, D, Z, P, H = S_[:, :5].T; flat = (P-D/2+(A-D/2)*H/Z)*Z/np.hypot(Z, A-D/2); L = np.stack([A*3**.5, D*3**.5, np.sqrt(A*A+D*D-A*D+Z*Z), np.sqrt((A-P)**2+(H+Z)**2), np.sqrt(D*D+P*P-D*P+H*H)]); mar = np.minimum(L-LO, HI-L).min(0)
            flat = np.minimum(flat, .8*Z); q = 1.5*np.minimum(flat, .12)+2.*np.minimum(mar, .012); q = np.where(mar < .003, q-1, q); o = np.argsort(-q)[:k]; return S_[o], q[o]
        (op, qo), (cl, qc) = good(op, 400), good(cl, 400); v = .25*np.abs(op[:, None, :5]-cl[None, :, :5]).sum(-1)-qo[:, None]-qc[None]; i, j = np.unravel_index(v.argmin(), v.shape); v = v[i, j]
        if best is None or v < best[0]: best = (v, op[i], cl[j])
    return best
def xml(P, R, tall, mass, zc):
    body, eq, act = "", "", ""
    for n in range(9):
        kids = ""
        for k, (i, j) in enumerate(E):
            if i != n: continue
            L = np.linalg.norm(P[j]-P[i]); v = (P[j]-P[i])/L; q = np.array([1+v[2], -v[1], v[0], 0]); q = q/np.linalg.norm(q) if np.linalg.norm(q) > 1e-6 else np.array([0, 1, 0, 0]); rob = 'contype="2" conaffinity="0"'
            spike = f'<geom type="capsule" fromto="0 0 {LO} 0 0 {LO+BEAK-.004}" size="0.004" mass="0.006" rgba="0.95 0.62 0.25 1" friction="0.8 0.02 0.001" condim="4" {rob}/>' if 12 <= k < 15 and BEAK else ""
            kids += f'''<body name="h{k}" quat="{F(q)}"><joint type="ball" damping="0.008" armature="4e-5"/><geom type="capsule" fromto="0 0 {NODE} 0 0 {.86*LO}" size="{RAD}" mass="{.7*MASS}" rgba="0.42 0.56 0.75 1" {rob}/>
             <body name="r{k}" pos="0 0 {L-LO}"><joint name="s{k}" type="slide" axis="0 0 1" ref="{L-LO}" range="0 {HI-LO}" damping="5" armature="0.2"/><geom type="capsule" fromto="0 0 {.3*LO} 0 0 {LO-RAD}" size="{.6*RAD}" mass="{.3*MASS}" rgba="0.85 0.87 0.9 1" {rob}/>{spike}</body></body>'''
            eq += f'<connect body1="r{k}" body2="n{j}" anchor="0 0 {LO}"/>'; act += f'<position name="a{k}" joint="s{k}" kp="1e5" kv="1000" ctrlrange="0 {HI-LO}" forcerange="{-MAXF} {MAXF}"/>'
        body += f'<body name="n{n}" pos="{F(P[n])}"><freejoint/><geom type="sphere" size="{NODE}" mass="0.015" rgba="0.2 0.22 0.27 1" contype="2" conaffinity="0" friction="0.8 0.02 0.001" condim="4"/>{kids}</body>'
    top = P[0, 2]; eq += "".join(f'<connect body1="hoist" body2="n{q}" anchor="{F(P[q]-[0, 0, top])}"/>' for q in range(3)); hoop = "".join(f'<geom type="capsule" fromto="0 0 0.08 {F(P[q]-[0, 0, top])}" size="0.005" mass="0.3" rgba="0.3 0.32 0.36 1" contype="0" conaffinity="0"/>' for q in range(3))
    return f'''<mujoco><option timestep="{DT}" integrator="implicitfast" cone="elliptic" impratio="10"/><visual><global offwidth="1280" offheight="1280"/><headlight ambient="0.5 0.5 0.55" diffuse="0.5 0.5 0.55" specular="0.1 0.1 0.1"/></visual><default><geom solref="0.004 1"/><equality solref="0.004 1"/></default>
    <asset><texture name="sky" type="skybox" builtin="gradient" rgb1=".24 .28 .34" rgb2=".14 .16 .2" width="256" height="256"/></asset><worldbody><light pos="0 0 3" dir="0.2 0.2 -1" directional="true" castshadow="false" diffuse="0.5 0.5 0.5"/><geom type="box" pos="0 0 -0.02" size="0.45 0.45 0.02" rgba="0.62 0.44 0.28 1" contype="1" conaffinity="3" friction="0.4"/>
    <body name="hoist" pos="0 0 {top}"><joint name="hz" type="slide" axis="0 0 1" damping="50"/><geom type="capsule" fromto="0 0 0.08 0 0 0.8" size="0.007" mass="2" rgba="0.3 0.32 0.36 1" contype="0" conaffinity="0"/>{hoop}</body>
    <body name="obj" pos="{OFF} {-.75*OFF} {tall/2+.0003}"><freejoint/><geom name="obj" type="cylinder" size="{R} {tall/2}" mass="{mass}" rgba="0.93 0.93 0.9 1" contype="1" conaffinity="3" condim="4" friction="0.4 0.01 0.001"/></body>{body}</worldbody><equality>{eq}</equality><actuator>{act}<position name="hoist" joint="hz" kp="20000" kv="2000"/></actuator></mujoco>'''
def run(name):
    global OFF; OFF = float(os.environ.get("OFF", ".0008" if name == "peg" else ".004"))
    R, tall, mass = OBJ[name]; grab = tall*dict(peg=.6, cup=.6, can=.75, bucket=.78)[name]; b = shapes(R, (tall-grab)/.6)
    if b is None: print(f"stretch {RATIO:g} spike {1000*BEAK:.0f} | {name}: no hand shape"); return
    _, op, cl = b; P1 = nodes(cl); P0 = nodes(op); drop = lambda q: grab-q[6]                       # finger node height so that the spike touches at the grab height
    raise0 = .10+tall; S = P0+[0, 0, drop(op)+raise0]; m = mujoco.MjModel.from_xml_string(xml(S, R, tall, mass, cl[6])); d = mujoco.MjData(m); log = []; ctl = np.append(lens(P0)-LO, 0.); aid = np.array([m.actuator(f'a{k}').id for k in range(21)]+[m.actuator('hoist').id]); d.ctrl[aid] = ctl; mujoco.mj_forward(m, d); peak = [0.]
    def go(L, z, secs, lab):
        nonlocal ctl
        new = np.append(L-LO, z); secs = max(secs, np.abs(new[:21]-ctl[:21]).max()/SPEED); n = int(secs/DT)
        for k in range(n):
            d.ctrl[aid] = ctl+(new-ctl)*(k+1)/n; mujoco.mj_step(m, d)
            if k % 40 == 0: log.append((d.qpos.copy(), lab)); peak[0] = max(peak[0], np.abs(d.actuator_force[aid[:21]]).max())
        ctl = new
    down = -raise0; n = 10; shift = lambda u: (P0[0, 2]+drop(op))-((op+(cl-op)*u)[2]+(op+(cl-op)*u)[4]+drop(op+(cl-op)*u))        # hoist height keeps the tips level while closing
    go(lens(P0), 0, .5, "Open"); go(lens(P0), down, 3, "Lower")
    for u in np.linspace(0, 1, n+1)[1:]: go(lens(nodes(op+(cl-op)*u)), down-shift(u), .1, "Close: same 21 struts")
    go(ctl[:21]+LO, ctl[21], 1, "Squeeze"); go(ctl[:21]+LO, ctl[21]+.15, 4, "Lift"); go(ctl[:21]+LO, ctl[21], 2, "Hold")
    o = m.body("obj").id; h = d.xpos[o][2]-tall/2; tilt = np.degrees(np.arccos(np.clip(d.xmat[o][8], -1, 1))); f = np.zeros(6); tot = 0
    for c in range(d.ncon): mujoco.mj_contactForce(m, d, c, f); tot += f[0]
    print(f"stretch {RATIO:g} spike {1000*BEAK:.0f} | {name}: width {2000*R:.0f} mm, {1000*mass:.0f} g ->", "OK" if h > .1 else "FAIL", f"lifted {1000*h:.0f} mm, tilt {tilt:.0f} deg, squeeze total {tot:.0f} N, peak motor {peak[0]:.0f} N, open/closed contact {2000*op[5]:.0f}/{2000*cl[5]:.0f} mm, finger nodes {2000*cl[3]:.0f} mm apart circle, spare stroke {1000*np.minimum(lens(P1)-LO, HI-lens(P1)).min():.0f} mm, t {d.time:.0f} s", flush=True); pickle.dump((m, log), open(f"{name}_{RATIO:g}_{1000*BEAK:.0f}.pkl", "wb"))
if __name__ == "__main__": run(sys.argv[1])
