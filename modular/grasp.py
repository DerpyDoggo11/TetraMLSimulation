"""The grasp algorithm: fingertip-level inverse kinematics along way points. Same code for both hands."""
from kit import *
ARM, WRIST = (1, 2, 0, 0, 2, 0), 0
class Grasp:
    sink = .004; plane = 1.0
    def __init__(s, hand, H=.75, xe=.33, tilt=12., yaw=None, arm=ARM, wrist=WRIST, zg=.060, rad=CUP_R, tall=CUP_H):
        s.r = r = build(arm, wrist, hand); s.ik = IK(r); s.H, s.xe, s.tilt, s.zg, s.rad, s.tall = H, xe, tilt, zg, rad, tall; s.box = (xe, xe+.6, -.4, .4, H-.35, H); s.arm, s.wrist = arm, wrist
        s.w = np.full(r.n, .02); s.up, s.tp = r.palm+r.ring, r.tips; s.x = r.P.copy(); st = s.x[r.palm]
        P = s.x[s.r.palm]; m = P.mean(0); ax = np.cross(P[1]-P[0], P[2]-P[0]); ax /= np.linalg.norm(ax)           # hand axis (points from the finger tips to the palm)
        s.tilt0 = np.degrees(np.arctan2(-ax[0], ax[2])) % 360; g = lambda y: pose(r, (0, 0, 0), s.tilt0, y)[:3]
        s.yaw = min(np.radians(range(0, 360, 5)), key=lambda y: np.linalg.norm(g(y)-g(y).mean(0)-P+m)); s.c0 = m-ax*(HAND["dz"]+HAND["h"]); s.yaw0 = s.yaw; s.yaw = np.radians(yaw) if yaw is not None else min((np.pi+k*2*np.pi/3 for k in range(3)), key=lambda y: abs((y-s.yaw0+np.pi) % (2*np.pi)-np.pi))
    def tuck(s, back=-.10, tilt=100., z=None):
        """Parked posture: arm folded back over the body so the robot can stand at the table edge. Becomes the start pose."""
        x, w = s.x, s.w.copy(); w[s.up] = 6; w[s.tp] = 2; hn = s.up+s.tp; s.ik.table = None; c1 = np.array([back, 0, z or s.H+.38])
        for q in range(1, 21): u = q/20; ref = x.copy(); ref[hn] = pose(s.r, s.c0+(c1-s.c0)*u, s.tilt0+(tilt-s.tilt0)*u, s.yaw, .055); x = s.ik.solve(x, ref, w, s.r.legs, it=8)
        s.tuck_miss = 1000*np.linalg.norm(x[s.up]-ref[s.up], axis=1).max(); s.x, s.c0, s.tilt0 = x, c1, tilt
        E = s.r.E; pt = x[E[:, 0]][:, None]*(1-np.linspace(0, 1, 21))[None, :, None]+x[E[:, 1]][:, None]*np.linspace(0, 1, 21)[None, :, None]; B = s.box
        s.inbox = int(((pt[..., 0] > B[0]-.015) & (pt[..., 2] > B[4]-.015) & (pt[..., 2] < B[5]+.015)).any(1).sum()); return x
    def swing(s, c, gap, n, load=None):
        """From standing upright to the hand hanging over c: the hand turns forward as one piece. Fingers keep their natural spread."""
        x, out, w = s.x, [], s.w.copy(); hn = s.up+s.tp; w[s.up] = 6; w[s.tp] = 2; s.ik.cup = None; s.ik.table = s.box
        for q in range(1, n+1):
            u = q/n; dy = (s.yaw-s.yaw0+np.pi) % (2*np.pi)-np.pi; ref = x.copy(); ref[hn] = pose(s.r, s.c0+(np.asarray(c)+[0, 0, s.zg]-s.c0)*u, s.tilt0+(s.tilt-s.tilt0)*min(1, 1.15*u), s.yaw0+dy*u, gap); x = s.ik.solve(x, ref, w, s.r.legs, it=8, load=load); out.append(x)
        s.stat = [round(float(z), 1) for z in (1000*np.linalg.norm(x[s.up]-ref[s.up], axis=1).max(), *s.ik.bad(x, s.r.legs)[:2], 0)]+[round(float(s.ik.bad(x, s.r.legs)[2]), 2)]; return out
    def park(s, c, gap=.057, n=16, back=.2, up=.10, lean=25.):
        """Plan backwards: from the pose above the cup, pull the arm back behind the table edge. Returns the way INTO the pose above the cup."""
        box, s.box = s.box, None
        if s.tp: x = s.swing(c, gap, 14)[-1]
        else:                                                                          # same body and wrist: take the posture found with the truss hand, then fit the rigid palm
            t = Grasp("truss", s.H, s.xe, s.tilt, np.degrees(s.yaw), s.arm, s.wrist, zg=s.zg); t.box = None; x = t.swing(c, gap, 14)[-1][:s.r.n]
        s.box = box; x = s.way(x, c, gap, 2, m=8, soft=6)[-1]; s.above = list(s.stat); path = [x]; w = s.w.copy(); w[s.up] = 6; w[s.tp] = 2; hn = s.up+s.tp; s.ik.table, s.ik.cup = box, None; err = 0
        for q in range(1, n+1):
            u = q/n; ref = x.copy(); ref[hn] = pose(s.r, np.asarray(c)+[-back*u, 0, s.zg+up*np.sin(u*np.pi/2)], s.tilt+lean*u, s.yaw, gap); x = s.ik.solve(x, ref, w, s.r.legs, it=8); path.append(x); err = max(err, 1000*np.linalg.norm(x[s.up]-ref[s.up], axis=1).max())
        E = s.r.E; tt = np.linspace(0, 1, 21)[None, :, None]; B = s.box; hit = 0
        for y in path: pt = y[E[:, 0]][:, None]*(1-tt)+y[E[:, 1]][:, None]*tt; hit = max(hit, int(((pt[..., 0] > B[0]) & (pt[..., 2] > B[5]-.03) & (pt[..., 2] < B[5]+.005)).any(1).sum()))
        bad = [s.ik.bad(y, s.r.legs) for y in path]; s.stat = ["above", *s.above, "| path: miss", round(float(err), 1), "stroke", round(float(max(b[0] for b in bad)), 1), "overlap", round(float(max(b[1] for b in bad)), 1), "volume", round(float(min(b[2] for b in bad)), 2), "struts in table", hit]
        s.x = path[-1]; return path[::-1]
    def target(s, c, gap):
        """Hand nodes for a cup whose bottom centre is at c; gap = finger centre to cup axis."""
        g = pose(s.r, np.asarray(c)+[0, 0, s.zg-(s.sink if s.tp else 0)], s.tilt, s.yaw, gap)                # palm a little lower: leaves the fingers travel to squeeze
        if s.tp: a = s.yaw+np.radians([0, 120, 240]); g[6:] = [[c[0]+gap*np.cos(q), c[1]+gap*np.sin(q), c[2]+s.zg+s.plane*gap*np.cos(q)*np.sin(np.radians(s.tilt))] for q in a]
        return g
    def way(s, x, c, gap, n, cup=None, soft=.5, planted=None, load=None, m=3):
        """n poses from x to the target. The hand follows a straight line; the rest of the body finds its own posture."""
        r = s.r; hn = s.up+s.tp; G = s.target(c, gap); a = x[hn].copy(); out = []; w = s.w.copy(); w[s.up] = soft if s.tp else 20; w[s.tp] = 20; s.ik.table = s.box; s.ik.cup = cup
        for q in range(1, n+m+1):
            ref = x.copy(); ref[hn] = a+(G-a)*min(1, q/n); x = s.ik.solve(x, ref, w, planted or r.legs, it=12, load=load); out.append(x)
        k = s.tp or r.palm; g = G[6:] if s.tp else G; v = s.ik.bad(x, r.legs); s.stat = [round(float(z), 1) for z in (1000*np.linalg.norm(x[k]-g, axis=1).max(), *v[:2], clash(r, x, cup) if cup else 0)]+[round(float(v[2]), 2)]; return out
if __name__ == "__main__":
    import sys, time
    hand, xe, tilt, zg = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]); t0 = time.time(); s = Grasp(hand, xe=xe, tilt=tilt, zg=zg); c = np.array([xe+.13, 0, s.H]); st = []; R = CUP_R+.008
    s.tuck(back=float(sys.argv[5])); x = s.swing(c+[-.02, 0, .10], .055, 36)[-1]; st.append(("swing", *s.stat)); y0 = s.tilt0
    for name, off, gap, n, cup in (("above", (-.02, 0, .10), R+.022, 4, 0), ("down", (0, 0, 0), R+.022, 8, 1), ("close", (0, 0, 0), R-.004, 5, 1), ("lift", (0, 0, .08), R-.004, 8, 2)):
        x = s.way(x, c+off, gap, n, None if cup == 0 else (*c[:2], s.H+(.08 if cup == 2 else 0), CUP_H, CUP_R), soft=2 if cup == 0 else .5)[-1]; st.append((name, *s.stat))
    L = np.linalg.norm(x[s.r.E[:, 1]]-x[s.r.E[:, 0]], axis=1)
    print(hand, "table", xe, "tilt", tilt, "grip height", zg, "yaw", round(np.degrees(s.yaw)), "tuck miss", round(s.tuck_miss), "struts in table", s.inbox, "| tip miss, stroke, overlap, clash, volume:", *st, round(time.time()-t0), "s")
