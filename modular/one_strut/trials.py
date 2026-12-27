import sys; from cup import *
for s in eval(sys.argv[1]):
    g = np.random.default_rng(100+s); a = dict(dx=g.uniform(-.03, .03), dy=g.uniform(-.03, .03), mass=g.uniform(.1, .3), mu=g.uniform(.5, .9))
    try: ok, w, i = pick(verbose=False, **a); print("seed", s, "OK  " if ok else "FAIL", f"dx {1000*a['dx']:.0f} dy {1000*a['dy']:.0f} mm {1000*a['mass']:.0f} g friction {a['mu']:.2f}", i, flush=True)
    except Exception as e: print("seed", s, "ERROR", repr(e)[:90], flush=True)
