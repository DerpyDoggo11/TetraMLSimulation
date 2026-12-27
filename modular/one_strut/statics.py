from uni import *
def forces(r, ik, x, load=()):
    """Static strut forces (+ = strut pushes) and foot loads."""
    n, m, k = r.n, len(r.E), len(r.legs); A = np.zeros((3*n, m+3*k)); b = np.zeros(3*n); W = ik.W.copy()
    for node, kg in list(ik.dead)+list(load): W[node] += kg
    b[2::3] = 9.81*W
    for e, (i, j) in enumerate(r.E): u = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); A[3*i:3*i+3, e] = -u; A[3*j:3*j+3, e] = u
    for q, l in enumerate(r.legs): A[3*l:3*l+3, m+3*q:m+3*q+3] = np.eye(3)
    f = np.linalg.lstsq(A, b, rcond=None)[0]; return f[:m], f[m:].reshape(k, 3)[:, 2], (x*W[:, None]).sum(0)/W.sum()
if __name__ == "__main__":
    import sys; from cup import *
    for arm in (ARM, ((0, 0, 0, 0, 0, 0, 0, 2, 1, 0), 0), ((0,)*9+(1,), 2), ((0, 0, 0, 0, 0, 0, 1, 0, 2, 0), 2), ((0, 0, 0, 0, 0, 0, 2, 0, 0, 0), 1)):
        p = Plan(arm=arm); c = np.array([XE+.12, 0, H+p.grab]); path = p.park(c+[-.02, 0, .13]); d = p.way(path[-1], c, p.op, 5, (c[0], c[1], H)); print(arm, "path", [round(float(v), 2) for v in p.path_state], "down", p.state)
        for t, x in (("park", path[0]), ("mid", path[7]), ("above", path[-1]), ("down", d[-1])): f, feet, com = forces(p.r, p.ik, x); k = np.argsort(-np.abs(f))[:3]; print("   ", t, "largest N", np.round(f[k]), "struts", p.r.E[k].tolist(), "feet", np.round(feet), "com", com.round(2))
