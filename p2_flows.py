"""Program 2 checks: localization for monotone potential flows (DC power and Weymouth gas).
Run: python3 p2_flows.py   (numpy, scipy)"""
import numpy as np
from scipy.optimize import minimize

# Block A: 0-1-2-3-0 with chord 0-2 ; bridge 3-4 ; block B: 4-5-6-4 with 5-7, 6-7 ; bridge 6-8 ; block C: 8-9-10-8 ;
# bridge 1-11 ; block D: 11-12-13-11
E = [(0,1),(1,2),(2,3),(3,0),(0,2),  (3,4),  (4,5),(5,6),(6,4),(5,7),(6,7),  (6,8),  (8,9),(9,10),(10,8),
     (1,11), (11,12),(12,13),(13,11)]
blk = ['A']*5 + ['bAB'] + ['B']*5 + ['bBC'] + ['C']*3 + ['bAD'] + ['D']*3
nV = 14
p = np.array([1.0,-0.4,0.3,-0.2, 0.5,-0.6,0.2,-0.3, -0.2,0.4,-0.1, 0.3,-0.5,0.2]); p -= p.mean()
c = np.linspace(0.8, 1.6, len(E))

def solve(edges, cvals, inj, law):
    """Minimize sum_e Phi_e(theta_i - theta_j) - p.theta with theta_0 = 0; return flows and potentials."""
    m = len(edges); I = np.array([e[0] for e in edges]); J = np.array([e[1] for e in edges])
    def obj(t):
        th = np.r_[0.0, t]; s = th[I] - th[J]
        if law == 'dc':
            val = 0.5*cvals*s**2; g = cvals*s
        else:   # Weymouth in squared-pressure differences: f = c sign(s) sqrt|s|, Phi = (2/3) c |s|^1.5
            val = (2/3)*cvals*np.abs(s)**1.5; g = cvals*np.sign(s)*np.sqrt(np.abs(s))
        grad = np.zeros(nV); np.add.at(grad, I, g); np.add.at(grad, J, -g); grad -= inj
        return val.sum() - inj @ th, grad[1:]
    r = minimize(obj, np.zeros(nV-1), jac=True, method='BFGS', options={'gtol':1e-13, 'maxiter':20000})
    th = np.r_[0.0, r.x]; s = th[I] - th[J]
    f = cvals*s if law == 'dc' else cvals*np.sign(s)*np.sqrt(np.abs(s))
    resid = np.zeros(nV); np.add.at(resid, I, f); np.add.at(resid, J, -f)
    return f, th, np.abs(resid - inj).max()

for law in ['dc', 'gas']:
    f0, th0, r0 = solve(E, c, p, law)
    print(f"== law {law}: base case solved, conservation residual {r0:.1e}")
    # Theorem 2.1: trip non-bridge edge (0,2) in block A
    keep = [k for k in range(len(E)) if E[k] != (0,2)]
    f1, th1, r1 = solve([E[k] for k in keep], c[keep], p, law)
    d = {}
    for kk, k in enumerate(keep):
        d.setdefault(blk[k], []).append(abs(f1[kk]-f0[k]))
    print("   T2.1 trip (0,2) in A, max |flow change| by region:", {b: f"{max(v):.1e}" for b, v in d.items()})
    dB = th1[[4,5,6,7]] - th0[[4,5,6,7]]
    print(f"   P2.3 potentials in block B shift by {dB.mean():+.4f} (spread {np.ptp(dB):.1e}): flows fixed, levels not")
    # Theorem 2.2: injection change at node 9 (block C) compensated at node 7 (block B): subtree = C, bCB, B
    dp = np.zeros(nV); dp[9] = 0.15; dp[7] = -0.15
    f2, th2, r2 = solve(E, c, p+dp, law)
    d = {}
    for k in range(len(E)):
        d.setdefault(blk[k], []).append(abs(f2[k]-f0[k]))
    print("   T2.2 injection C->B, max |flow change| by region:", {b: f"{max(v):.1e}" for b, v in d.items()})
