from uni import *
def gain(r, x):
    """mm of movement of every node per 1 mm error in every strut (random signs), feet pinned."""
    n, m = r.n, len(r.E); R = np.zeros((m, 3*n))
    for e, (i, j) in enumerate(r.E): u = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); R[e, 3*i:3*i+3] = -u; R[e, 3*j:3*j+3] = u
    free = [3*i+q for i in range(n) if i not in r.legs for q in range(3)]; K = np.linalg.pinv(R[:, free]); G = np.zeros(3*n); G[free] = (K**2).sum(1); return np.sqrt(G.reshape(n, 3).sum(1))
if __name__ == "__main__":
    from cup import *; np.set_printoptions(precision=1, suppress=True, linewidth=220); p = Plan(); c = np.array([XE+.12, 0, H+p.grab]); path = p.park(c+[-.02, 0, .13])
    print("rest shape", gain(p.r, p.r.P)); print("park", gain(p.r, path[0])); print("above", gain(p.r, path[-1])); x = path[0]; cid = p.ik.cid; v = np.linalg.det(x[cid[:, 1:]]-x[cid[:, 0]][:, None])/p.ik.cv; print("cell volumes park", v, "\ncells", cid[np.argsort(v)[:6]].tolist())
    n, m = p.r.n, len(p.r.E); R = np.zeros((m, 3*n))
    for e, (i, j) in enumerate(p.r.E): u = (x[j]-x[i])/np.linalg.norm(x[j]-x[i]); R[e, 3*i:3*i+3] = -u; R[e, 3*j:3*j+3] = u
    s = np.linalg.svd(R, compute_uv=False); print("smallest stiffness modes", s[-9:]); hub = [0, 1, 2, 3, 4, 5]; print("hub nodes", x[hub].round(3).tolist(), "hub lengths", p.r.lo[0], np.linalg.norm(x[p.r.E[:12, 1]]-x[p.r.E[:12, 0]], axis=1).round(3))
