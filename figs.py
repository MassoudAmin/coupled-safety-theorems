import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import minimize
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':8,'axes.linewidth':0.6,
 'axes.spines.top':False,'axes.spines.right':False,'xtick.major.width':0.6,'ytick.major.width':0.6,'lines.linewidth':1.5})
INK='#111111'; GRAY='#8a8a8a'; LIGHT='#d0d0d0'
rng=np.random.default_rng(7)
# ---- Fig 1A: SIS
n,h,beta,delta,wbar=5,0.2,0.8,0.3,0.02
A=np.array([[0,1,0,0,1],[1,0,1,0,0],[0,1,0,1,0],[0,0,1,0,1],[1,0,0,1,0]],float)/2
b=0.10*np.ones(n); T=150; u=0.581269
step=lambda x,w: x+h*((1-x)*beta*(1-u)*(A@x)-delta*x)+h*w
z=b.copy(); Z=[z.max()]
for k in range(T): z=step(z,wbar*np.ones(n)); Z.append(z.max())
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6))
a=ax[0]
for _ in range(150):
    x=rng.uniform(0,b); X=[x.max()]
    for k in range(T): x=step(x,rng.uniform(0,wbar,n)); X.append(x.max())
    a.plot(X,color=LIGHT,lw=0.5)
a.plot(Z,color=INK,lw=1.8,label='Worst-case trajectory')
a.axhline(0.30,color=INK,ls='--',lw=0.8); a.text(T,0.305,'Limit',ha='right',va='bottom')
a.plot([],[],color=LIGHT,lw=1.5,label='150 sampled trajectories')
a.set_xlabel('Step k'); a.set_ylabel('Largest infected share'); a.set_ylim(0,0.34); a.legend(frameon=False,loc='lower right')
a.set_title('A', loc='left', fontweight='bold')
# ---- Fig 1B: localization
E=[(0,1),(1,2),(2,3),(3,0),(0,2),(3,4),(4,5),(5,6),(6,4),(5,7),(6,7),(6,8),(8,9),(9,10),(10,8),(1,11),(11,12),(12,13),(13,11)]
blk=['A']*5+['A–B']+['B']*5+['B–C']+['C']*3+['A–D']+['D']*3
nV=14; p=np.array([1.0,-0.4,0.3,-0.2,0.5,-0.6,0.2,-0.3,-0.2,0.4,-0.1,0.3,-0.5,0.2]); p-=p.mean(); c=np.linspace(0.8,1.6,len(E))
def solve(edges,cv,inj,law):
    I=np.array([e[0] for e in edges]); J=np.array([e[1] for e in edges])
    def obj(t):
        th=np.r_[0.0,t]; s=th[I]-th[J]
        if law=='dc': val=0.5*cv*s**2; g=cv*s
        elif law=='gas': val=(2/3)*cv*np.abs(s)**1.5; g=cv*np.sign(s)*np.sqrt(np.abs(s))
        else: val=2.5*cv*(1-np.cos(s)); g=2.5*cv*np.sin(s)
        gr=np.zeros(nV); np.add.at(gr,I,g); np.add.at(gr,J,-g); gr-=inj
        return val.sum()-inj@th, gr[1:]
    r=minimize(obj,np.zeros(nV-1),jac=True,method='BFGS',options={'gtol':1e-13,'maxiter':20000})
    th=np.r_[0.0,r.x]; s=th[I]-th[J]
    return cv*s if law=='dc' else (cv*np.sign(s)*np.sqrt(np.abs(s)) if law=='gas' else 2.5*cv*np.sin(s))
order=['A','A–B','B','B–C','C','A–D','D']; res={}
for law,scale in [('dc',1.0),('gas',1.0),('ac',0.8)]:
    f0=solve(E,c,p*scale,law); keep=[k for k in range(len(E)) if E[k]!=(0,2)]
    f1=solve([E[k] for k in keep],c[keep],p*scale,law); d={}
    for kk,k in enumerate(keep): d[blk[k]]=max(d.get(blk[k],0),abs(f1[kk]-f0[k]))
    res[law]=[max(d[o],1e-13) for o in order]
a=ax[1]; xs=np.arange(len(order)); w=0.27
for i,(law,col,lab,hatch) in enumerate([('dc',INK,'DC power flow',''),('gas',GRAY,'Gas (Weymouth)',''),('ac','white','Lossless AC','////')]):
    a.bar(xs+(i-1)*w,res[law],w,color=col,edgecolor=INK,lw=0.5,hatch=hatch,label=lab)
a.set_yscale('log'); a.set_ylim(1e-13,1); a.set_xticks(xs); a.set_xticklabels(order)
a.axhline(1e-8,color=INK,ls=':',lw=0.8); a.text(6.45,1.4e-8,'Solver tolerance',ha='right',va='bottom',fontsize=7)
a.set_ylabel('Largest change in line flow'); a.set_xlabel('Block or bridge (line removed in block A)')
a.legend(frameon=False,loc='upper right',fontsize=7); a.set_title('B',loc='left',fontweight='bold')
fig.tight_layout(); fig.savefig('Fig1.png',dpi=600); fig.savefig('Fig1.tif',dpi=600)
# ---- Fig 2
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6)); a=ax[0]; gamma,eps=2.0,0.05
for L,ls,lab in [(0.30,'-','γκ = 0.6'),(0.45,'--','γκ = 0.9'),(0.50,':','γκ = 1.0'),(0.52,'-.','γκ = 1.04')]:
    x=0; X=[0]
    for t in range(60): x=gamma*(eps+L*x); X.append(x)
    a.plot(X,color=INK,ls=ls,lw=1.3,label=lab)
    if gamma*L<1: a.axhline(gamma*eps/(1-gamma*L),color=GRAY,lw=0.6)
a.set_ylim(0,2.2); a.set_xlabel('Step k'); a.set_ylabel('Distance from data, |x$_k$|'); a.legend(frameon=False,fontsize=7,loc='upper right')
a.text(59,0.27,'bound 0.25',ha='right',fontsize=7,color='#444444'); a.text(59,1.03,'bound 1.0',ha='right',fontsize=7,color='#444444')
a.set_title('A',loc='left',fontweight='bold')
a=ax[1]; vals=[0.107,0.00427,0.00073]; labs=['Global bound\n(Theorem 7)','Local bound\n(Theorem 8)','Observed\ndrift']
a.bar(range(3),vals,0.55,color=[INK,GRAY,'white'],edgecolor=INK,lw=0.6)
a.set_yscale('log'); a.set_ylim(1e-4,0.5); a.set_xticks(range(3)); a.set_xticklabels(labs)
for i,v in enumerate(vals): a.text(i,v*1.25,f'{v:.2g}',ha='center',va='bottom',fontsize=7)
a.set_ylabel('Largest deviation from ideal path'); a.set_title('B',loc='left',fontweight='bold')
fig.tight_layout(); fig.savefig('Fig2.png',dpi=600); fig.savefig('Fig2.tif',dpi=600)
print(res)
