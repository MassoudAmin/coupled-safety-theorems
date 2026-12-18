"""Second-round checks: lossless AC localization (Theorem 7.4), local data-coverage bound (Theorem 13.2),
one common cause (Theorem 8.4). Run: python3 p4_new.py"""
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(5)
# ---- Theorem 7.4: lossless AC, fixed |V|=1, P_ij = b sin(th_i - th_j), solution with |diff| < pi/2
E = [(0,1),(1,2),(2,3),(3,0),(0,2),(3,4),(4,5),(5,6),(6,4),(5,7),(6,7),(6,8),(8,9),(9,10),(10,8),(1,11),(11,12),(12,13),(13,11)]
blk = ['A']*5+['bAB']+['B']*5+['bBC']+['C']*3+['bAD']+['D']*3
nV=14; p=np.array([1.0,-0.4,0.3,-0.2,0.5,-0.6,0.2,-0.3,-0.2,0.4,-0.1,0.3,-0.5,0.2]); p-=p.mean(); p*=0.8
b=np.linspace(2.0,3.0,len(E))
def solve(edges,bv,inj):
    I=np.array([e[0] for e in edges]); J=np.array([e[1] for e in edges])
    def obj(t):
        th=np.r_[0.0,t]; s=th[I]-th[J]
        g=bv*np.sin(s); grad=np.zeros(nV); np.add.at(grad,I,g); np.add.at(grad,J,-g); grad-=inj
        return (bv*(1-np.cos(s))).sum()-inj@th, grad[1:]
    r=minimize(obj,np.zeros(nV-1),jac=True,method='BFGS',options={'gtol':1e-13,'maxiter':20000})
    th=np.r_[0.0,r.x]; s=th[I]-th[J]; f=bv*np.sin(s)
    res=np.zeros(nV); np.add.at(res,I,f); np.add.at(res,J,-f)
    return f, np.abs(s).max(), np.abs(res-inj).max()
f0,m0,r0=solve(E,b,p); keep=[k for k in range(len(E)) if E[k]!=(0,2)]
f1,m1,r1=solve([E[k] for k in keep],b[keep],p)
d={}
for kk,k in enumerate(keep): d.setdefault(blk[k],[]).append(abs(f1[kk]-f0[k]))
print(f"T7.4 lossless AC: largest angle difference {np.degrees(m0):.1f} deg before, {np.degrees(m1):.1f} deg after; residuals {r0:.1e}, {r1:.1e}")
print("     max |flow change| by region:", {k:f"{max(v):.1e}" for k,v in d.items()})
# ---- Theorem 13.2: local kappa(r) on the tube around the reference (same loop as p3_learned.py)
A=np.array([[1.0,0.1],[0.0,1.0]]); B=np.array([[0.0],[0.1]]); K=np.array([[16.0,6.0]]); M=A-B@K
g=lambda x: 0.8*np.sin(2.0*x[...,0])+0.3*x[...,1]**2
T=300; ts=np.arange(T+1); r2=0.4*np.cos(0.05*ts); r1=np.r_[0.0,np.cumsum(0.1*r2[:-1])]; R=np.stack([r1,r2],1)
rng3=np.random.default_rng(3); P=R[rng3.integers(0,T+1,4000)]+rng3.uniform(-0.05,0.05,(4000,2))
feats=lambda x: np.stack([np.ones(len(x)),x[:,0],x[:,1],x[:,0]**2,x[:,0]*x[:,1],x[:,1]**2,x[:,0]**3],1)
w=np.linalg.lstsq(feats(P),g(P),rcond=None)[0]; ghat=lambda x: feats(np.atleast_2d(x))@w
err=lambda x: ghat(x)-g(x)
Q=R[rng3.integers(0,T+1,40000)]+rng3.uniform(-0.05,0.05,(40000,2)); eps=np.abs(err(Q)).max()
gam=sum(np.linalg.norm(np.linalg.matrix_power(M,k)@B) for k in range(2000))
def kappa(rad):  # sampled Lipschitz constant of the error within distance rad of the data tube
    Z=R[rng.integers(0,T+1,100000)]+rng.uniform(-0.05-rad,0.05+rad,(100000,2)); h=1e-6
    gx=(err(Z+[h,0])-err(Z))/h; gy=(err(Z+[0,h])-err(Z))/h; return np.sqrt(gx**2+gy**2).max()
best=None
for rad in np.geomspace(1e-4,0.5,60):
    k=kappa(rad)
    if gam*(eps+k*rad)<=rad: best=(rad,k); break
x=R[0].copy(); dev=0
for t in range(T):
    u=-K@(x-R[t])+np.linalg.pinv(B)@(R[t+1]-A@R[t])-ghat(x); x=A@x+(B@(u+g(x))).ravel(); dev=max(dev,np.linalg.norm(x-R[t+1]))
print(f"T13.2 eps={eps:.4f} gamma={gam:.4f}; smallest radius r with gamma*(eps+kappa(r) r) <= r: r={best[0]:.5f} (kappa(r)={best[1]:.3f}); observed max drift {dev:.5f}; global bound of T13.1 was 0.107")
# ---- Theorem 8.4: one common cause; chain stays a chain, observation cuts an interval of s
s=np.linspace(0,1,2001)
x=np.stack([0.3*s, 0.2+0.5*s**2],1)  # c(s) nondecreasing
ok=True
for k in range(30):
    u=np.array([-0.1,-0.05]); dk=np.stack([0.02*s,0.01*np.sqrt(s)],1)
    x=np.stack([x[:,0]+0.2*x[:,1]**2+u[0]+dk[:,0]+0.1, 0.9*x[:,1]+0.1*np.tanh(x[:,0])+u[1]+dk[:,1]+0.05],1)
    ok&= np.all(np.diff(x,axis=0)>=-1e-12)
    yv=(x[:,0]>np.median(x[:,0])); idx=np.where(yv)[0]; ok&= (idx.max()-idx.min()+1==len(idx))
print("T8.4 cooperative map, one common cause: states stay ordered in s and each threshold reading picks an interval of s:", bool(ok))
