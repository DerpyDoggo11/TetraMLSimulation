import sys; import hook; from hook import *
q, z, ps, up = eval(sys.argv[1]); hook.PSI, hook.UP = np.radians(ps), np.radians(up); kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[2:])}; kw["steps"] = int(kw.get("steps", 2)); n = "hook_"+"".join(map(str, q))+f"_{z}_{ps}_{up}_{kw.get('mass', 5):g}.pkl"
ok, w, i = carry(**limbs(q, z), **kw); print("SUCCESS" if ok else "FAILED", sys.argv[1], i, flush=True); pickle.dump((w.m, w.log), open(n, "wb"))
