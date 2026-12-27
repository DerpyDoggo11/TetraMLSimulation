"""Motor force needed to stand still, along the whole motion (feet carry load + friction, least-squares split)."""
import sys; from grasp import *
def forces(g, x, load=0.):
    r = g.r; n, m = r.n, len(r.E); A = np.zeros((3*n, m+9)); b = np.zeros(3*n); W = g.ik.W.copy(); W[g.up[:3]] += load/3; b[2::3] = 9.81*W
    for k, (i, j) in enumerate(r.E): u = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); A[3*i:3*i+3, k] = -u; A[3*j:3*j+3, k] = u                     # strut push spreads its ends
    for q, l in enumerate(r.legs):
        for a in range(3): A[3*l+a, m+3*q+a] = 1
    f = np.linalg.lstsq(A, b, rcond=None)[0]; return f[:m], f[m:].reshape(3, 3), np.linalg.norm(A@f-b)
if __name__ == "__main__":
    for hand in ("truss", "grip"):
        g = Grasp(hand, zg=.062 if hand == "truss" else .05); c = np.array([.47, 0, .75]); p = g.park(c+[-.02, 0, .1]); x = p[-1]; R = .043; cup = (*c[:2], .75, CUP_H, CUP_R); d = g.way(x, c, R+.022, 6, cup); l = g.way(d[-1], c+[0, 0, .09], R, 6, None)
        for name, y in (("parked", p[0]), ("halfway", p[8]), ("above", x), ("at cup", d[-1]), ("lifted 0.2 kg", l[-1])):
            f, feet, res = forces(g, y, .2 if "lift" in name else 0); C = np.array(g.r.cls); live = g.r.hi > g.r.lo; k = int(np.argmax(np.abs(f)))
            com = (y*g.ik.W[:, None]).sum(0)/g.ik.W.sum(); print(f"{hand:6s}{name:14s}", {s: round(float(np.abs(f[(C == s) & live]).max(initial=0))) for s in "SML"}, "N | worst strut", g.r.E[k].tolist(), g.r.cls[k], "| feet up", np.round(feet[:, 2]), "| mass", round(g.ik.W.sum(), 1), "com", np.round(com, 2), "feet", np.round(y[g.r.legs][:, :2], 2).tolist(), "residual", round(res, 3))
