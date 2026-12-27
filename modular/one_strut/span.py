"""One strut size only. Hand = 8-sided hub + 3 limbs (21 equal struts). Which object widths can the three tips close on?
beak = the outer strut simply runs on past the finger node as a thin passive spike (no extra motor)."""
import numpy as np
COND = .33
def span(lo, ratio, beak, rad, node, tall=.09, n=15, full=False):
    """All symmetric hand shapes within stroke; returns graspable widths (contact circle) in mm."""
    hi = lo*ratio; g = lambda a, b, k=n: np.linspace(a, b, k)
    ra, rd = g(lo/3**.5, hi/3**.5, 9), g(lo/3**.5, hi/3**.5, 9); dz = g(.2*lo, hi, 13); rho = g(node*1.25, 1.3*hi, 34); h = g(.25*lo, 1.0*hi, 24)
    A, D, Z, P, H = np.meshgrid(ra, rd, dz, rho, h, indexing="ij"); A, D, Z, P, H = (q.ravel() for q in (A, D, Z, P, H)); ok = lambda v: (v >= lo) & (v <= hi)
    m = ok(np.sqrt(A*A+D*D-A*D+Z*Z)); A, D, Z, P, H = (q[m] for q in (A, D, Z, P, H)); sh, lg = np.sqrt(D*D+P*P-D*P+H*H), np.sqrt((A-P)**2+(H+Z)**2); m = ok(sh) & ok(lg)
    m &= Z > .45*lo                                                                                     # palm and ring may not be nearly flat either
    m &= (P-D/2+(A-D/2)*H/Z)*Z/np.hypot(Z, A-D/2) > COND*lo                                                                       # finger joint stays well away from the flat (weak, imprecise) position
    A, D, Z, P, H, lg = (q[m] for q in (A, D, Z, P, H, lg)); c = P-beak*(A-P)/lg if beak else P-node; zc = -beak*(H+Z)/lg if beak else 0*P      # contact radius, height of the contact (finger node at 0)
    R = np.maximum(c, 0); top = zc+np.minimum(tall, 4*R+.02)*.6; good = c > -.002                         # object reaches this far above the contact
    for t in np.linspace(0, 1, 15):                                                                     # struts must stay outside the object
        for (r0, z0) in ((A, H+Z),): x, z = r0+(P-r0)*t, z0*(1-t); good &= (z > top) | (x-rad > R-(.004 if t > .93 else 0)) if t < .97 or beak else True
        X, Y, z = D*.5*(1-t)+P*t, D*.866*(1-t), H*(1-t); good &= (z > top) | (np.hypot(X, Y)-rad > R-(.004 if t > .93 else 0)) if t < .97 or beak else True
    if beak:
        for t in np.linspace(0, 1, 6): x, z = P+(c-P)*t, zc*t; good &= (z > top) | (x > R-.001)
    good &= (P*3**.5 > 2*node+.002); q = (A, D, Z, P, H, c, zc); return np.array(q).T[good] if full else (2000*R[good].min(), 2000*R[good].max()) if good.any() else (np.nan, np.nan)
if __name__ == "__main__":
    print("strut length mm | stretch | spike | narrowest - widest object mm")
    for name, lo, rad, node in (("small", .105, .006, .008), ("medium", .18, .009, .012), ("large", .30, .014, .022)):
        for ratio in (1.52, 2., 3.):
            print(f"{name:7s} {1000*lo:.0f}-{1000*lo*ratio:.0f}", *(f"| spike {1000*b:3.0f}: {'%.0f - %.0f' % span(lo, ratio, b, rad, node)}" for b in (0, .25*lo, .5*lo)))
