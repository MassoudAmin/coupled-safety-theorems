"""Program 1 checks: Theorem 1.1, Example 1.4(a), Example 1.4(b).
Run: python3 p1_monotone.py   (numpy only)"""
import numpy as np
rng = np.random.default_rng(7)

# ---------- Theorem 1.1: networked SIS epidemic, cooperative, one-sided limit ----------
n, h, beta, delta, wbar = 5, 0.2, 0.8, 0.3, 0.02
A = np.array([[0,1,0,0,1],[1,0,1,0,0],[0,1,0,1,0],[0,0,1,0,1],[1,0,0,1,0]], float) / 2.0
assert h*(beta*A.sum(1).max() + delta) <= 1.0          # makes the update map cooperative on [0,1]^n
c = 0.30 * np.ones(n)                                   # safety: infected share <= 0.30 at every node
b = 0.10 * np.ones(n)                                   # information set I = [0, b]
T = 150

def step(x, u, w):
    return x + h*((1-x)*beta*(1-u)*(A@x) - delta*x) + h*w

def worst(u_seq):
    z = b.copy(); traj = [z]
    for k in range(T):
        z = step(z, u_seq[k], wbar*np.ones(n)); traj.append(z)
    return np.array(traj)

def safe_const(u):
    return np.all(worst(np.full((T, n), u)) <= c + 1e-12)

lo, hi = 0.0, 1.0
for _ in range(50):
    mid = (lo+hi)/2
    lo, hi = (lo, mid) if safe_const(mid) else (mid, hi)
u_star = hi
print(f"T1.1 minimal constant control keeping the single worst trajectory safe: u* = {u_star:.6f}")
print(f"     peak of worst trajectory at u*: {worst(np.full((T,n),u_star)).max():.6f} (limit 0.30)")
print(f"     at u* - 0.01 the worst trajectory peaks at {worst(np.full((T,n),u_star-0.01)).max():.6f} -> unsafe")

# Monte Carlo: random initial states in I, random disturbances, the SAME open-loop input
U = np.full((T, n), u_star); Z = worst(U)
viol, dom = 0, 0
for _ in range(20000):
    x = rng.uniform(0, b)
    for k in range(T):
        x = step(x, U[k], rng.uniform(0, wbar, n))
        dom += np.any(x > Z[k+1] + 1e-12)
        viol += np.any(x > c + 1e-12)
print(f"     Monte Carlo, 20,000 runs x {T} steps: limit violations = {viol}, worst-trajectory dominance failures = {dom}")

# Converse construction: a full-state feedback law, run from b against wbar, yields an open-loop sequence
def fb(x):  # an arbitrary state-feedback law
    return np.clip(4.0*x, 0, 1)
z = b.copy(); useq = []
for k in range(T):
    u = fb(z); useq.append(u); z = step(z, u, wbar*np.ones(n))
useq = np.array(useq)
print(f"     feedback law from b vs wbar: peak {worst(useq).max():.6f}; replayed open-loop, MC violations:", end=" ")
viol = 0
for _ in range(5000):
    x = rng.uniform(0, b)
    for k in range(T):
        x = step(x, useq[k], rng.uniform(0, wbar, n)); viol += np.any(x > worst(useq)[k+1] + 1e-12)
print(viol, "dominance failures")

# ---------- Example 1.4(a): two-sided limit, one bit per step ----------
# x+ = 2x + u, |u| <= 1, K = [-1, 1], I = [-0.6, 0.6]
a_lo, a_hi = -0.6, 0.6
need_lo, need_hi = -1 - 2*a_lo, 1 - 2*a_hi          # u >= 0.2 and u <= -0.2
print(f"\nEx1.4a no observation: need u >= {need_lo:.1f} and u <= {need_hi:.1f} -> infeasible: {need_lo > need_hi}")
x = rng.uniform(-0.6, 0.6, 200000); mx = 0
for k in range(200):
    x = 2*x - 0.6*np.sign(x); mx = max(mx, np.abs(x).max())
print(f"       sign-bit policy u = -0.6 sign(x), 200,000 starts x 200 steps: max |x| = {mx:.6f} (<= 0.6)")

# ---------- Example 1.4(b): order hull is not exact in two dimensions ----------
s = np.linspace(0, 1, 100001); D = np.stack([s, s], 1)       # information set: diagonal segment
def exact_ok(post):       # common u exists keeping 2x+u in [0,1]^2 for all x in post
    w = 2*(post.max(0) - post.min(0)); return np.all(w <= 1 + 1e-12)
for y, mask in [(1, D[:,0] >= 0.5), (0, D[:,0] < 0.5)]:
    post = D[mask]
    hull = np.array([[post[:,0].min(), 0.0], [post[:,0].max(), 1.0]])  # hull of D intersected with the cell
    print(f"Ex1.4b y={y}: exact posterior widths {post.max(0)-post.min(0)} -> viable {exact_ok(post)}; "
          f"hull-cell widths {hull.max(0)-hull.min(0)} -> viable {exact_ok(hull)}")
