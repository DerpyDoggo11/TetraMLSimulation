"""Random cups: position +-3 cm, 100-300 g, finger friction 0.5-0.9. Same seed = same cup for every hand and setting."""
import sys; from sim import *
hand, seeds, kw = sys.argv[1], eval(sys.argv[2]), {k: float(v) for k, v in (a.split("=") for a in sys.argv[3:])}
for s in seeds:
    r = np.random.default_rng(100+s); dx, dy, mass, mu = r.uniform(-.03, .03), r.uniform(-.03, .03), r.uniform(.1, .3), r.uniform(.5, .9)
    try: ok, w, i = pick(hand, dx, dy, mass, mu, verbose=False, **kw); print(hand, kw, "seed", s, "OK  " if ok else "FAIL", f"dx {1000*dx:.0f} dy {1000*dy:.0f} mm, {1000*mass:.0f} g, friction {mu:.2f} | lifted {i['height']:.0f} mm, tilt {i['tilt']:.0f} deg, {i['time']:.0f} s, strut overlap {i['overlap']:.1f} mm, peak", {k: round(float(v)) for k, v in i["peak"].items()}, flush=True)
    except Exception as e: print(hand, "seed", s, "ERROR", repr(e)[:80], flush=True)
