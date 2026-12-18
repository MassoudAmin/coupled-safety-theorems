"""Program 3 checks: data-coverage small gain (Theorem 3.1), sharpness (Example 3.2),
per-step vs trajectory coverage and certify-then-fail (Proposition 3.3).  Run: python3 p3_learned.py"""
import numpy as np
rng = np.random.default_rng(3)

# ---- Example 3.2: x+ = gamma*(eps + L x), nominal x = 0, D = {0}
gamma, eps = 2.0, 0.05
for L in [0.30, 0.45, 0.50, 0.60]:
    x = 0.0; xs = []
    for t in range(400):
        x = gamma*(eps + L*x); xs.append(x)
    bound = gamma*eps/(1-gamma*L) if gamma*L < 1 else np.inf
    print(f"Ex3.2 gamma*L = {gamma*L:.2f}: sup|x| over 400 steps = {max(xs):.6f}; Theorem 3.1 bound = {bound:.6f}")

# ---- Theorem 3.1 on a nonlinear tracking loop with a fitted model
# true: x+ = A x + B (u + g(x)),  g unknown;  controller u = -K (x - r_t) + B^+ (r_{t+1} - A r_t) - ghat(x)
A = np.array([[1.0, 0.1],[0.0, 1.0]]); B = np.array([[0.0],[0.1]])
K = np.array([[16.0, 6.0]])                     # places eig(A - B K) inside the unit circle
M = A - B @ K; print("   closed-loop eigenvalues", np.round(np.linalg.eigvals(M), 3))
g = lambda x: 0.8*np.sin(2.0*x[...,0]) + 0.3*x[...,1]**2
T = 300; ts = np.arange(T+1)
r2 = 0.4*np.cos(0.05*ts); r1 = np.r_[0.0, np.cumsum(0.1*r2[:-1])]
r = np.stack([r1, r2], 1)                       # a feasible reference: r1(t+1) = r1(t) + 0.1 r2(t)
# nominal (perfect-model) trajectory equals r if started on r; build feedforward so that x = r exactly
Bp = np.linalg.pinv(B)
# training data: points within 0.05 of the reference path
P = r[rng.integers(0, T+1, 4000)] + rng.uniform(-0.05, 0.05, (4000, 2))
feats = lambda x: np.stack([np.ones(len(x)), x[:,0], x[:,1], x[:,0]**2, x[:,0]*x[:,1], x[:,1]**2, x[:,0]**3], 1)
w = np.linalg.lstsq(feats(P), g(P), rcond=None)[0]
ghat = lambda x: feats(np.atleast_2d(x)) @ w
# epsilon_D on D (dense check on the tube of radius 0.05 around r)
Q = r[rng.integers(0, T+1, 40000)] + rng.uniform(-0.05, 0.05, (40000, 2))
eps_D = np.abs(ghat(Q) - g(Q)).max()
# Lipschitz constant of (ghat - g) on a wide box, from gradient samples (numerical estimate)
Z = rng.uniform(-1.5, 1.5, (200000, 2)); hh = 1e-6
err = lambda x: ghat(x) - g(x)
gx = (err(Z + [hh,0]) - err(Z)) / hh; gy = (err(Z + [0,hh]) - err(Z)) / hh
Lerr = np.sqrt(gx**2 + gy**2).max()
# incremental gain from the injected error e (scalar, enters through B) to the state deviation
gam = sum(np.linalg.norm(np.linalg.matrix_power(M, k) @ B) for k in range(2000))
dist_tube = lambda x: max(0.0, np.min(np.linalg.norm(r - x, axis=1)) - 0.05)
print(f"T3.1 eps_D = {eps_D:.4f}, L = {Lerr:.3f} (estimate), gamma = {gam:.4f}, gamma*L = {gam*Lerr:.3f}")
# simulate the true loop from r_0
x = r[0].copy(); devs = []
for t in range(T):
    u = -K @ (x - r[t]) + Bp @ (r[t+1] - A @ r[t]) - ghat(x)
    x = A @ x + (B @ (u + g(x))).ravel()
    devs.append(np.linalg.norm(x - r[t+1]))
bound = gam*eps_D/(1 - gam*Lerr)
print(f"     max deviation from nominal over {T} steps = {max(devs):.5f}; Theorem 3.1 bound = {bound:.5f}; "
      f"holds: {max(devs) <= bound}")

# ---- Proposition 3.3
alpha, Tstep = 0.05, 50
print(f"\nP3.3 per-step coverage 0.95, {Tstep} independent steps: trajectory coverage = {(1-alpha)**Tstep:.3f}")
n, reps = 200, 20000; kstar = int(np.ceil((n+1)*(1-alpha)))
score = lambda size: np.abs(rng.standard_normal((size, Tstep))).max(1)     # trajectory score: max error
q_true = np.quantile(score(400000), 1-alpha)
for q in [q_true*0.98, q_true, q_true*1.02]:
    bad = 0; cert = 0
    for _ in range(reps):
        cal = np.sort(score(n)); c_ok = cal[kstar-1] <= q
        s = score(1)[0]; cert += c_ok; bad += c_ok and (s > q)
    print(f"     margin q = {q:.3f}: certified {cert/reps:.3f} of the time; P(certified and next run exceeds q) = {bad/reps:.4f} (<= {alpha})")
