"""IEEE 118-bus test of Theorems 3 and 5: every single-branch outage that leaves the network connected,
under DC, lossless AC (sine), and Weymouth (square-root) laws on the 118-bus topology."""
import numpy as np, networkx as nx, pandapower.networks as pn, warnings
from scipy.optimize import minimize
warnings.filterwarnings('ignore')
net=pn.case118()
idx={b:i for i,b in enumerate(net.bus.index)}; n=len(idx)
E=[]; w=[]
for _,r in net.line.iterrows():
    if r.in_service: E.append((idx[r.from_bus],idx[r.to_bus])); w.append(1.0/max(r.x_ohm_per_km*r.length_km,1e-3))
for _,r in net.trafo.iterrows():
    if r.in_service: E.append((idx[r.hv_bus],idx[r.lv_bus])); w.append(1.0/max(r.vk_percent,1e-3)*100)
w=np.array(w); w=w/np.median(w)
p=np.zeros(n)
for _,r in net.load.iterrows(): p[idx[r.bus]]-=r.p_mw
for _,r in net.gen.iterrows(): p[idx[r.bus]]+=r.p_mw
p-=p.mean(); p=p/np.abs(p).max()
G=nx.MultiGraph(); G.add_nodes_from(range(n))
for k,(a,b) in enumerate(E): G.add_edge(a,b,key=k)
bridges=set()
for a,b in nx.bridges(nx.Graph(G)):
    ks=[k for k,(x,y) in enumerate(E) if {x,y}=={a,b}]
    if len(ks)==1: bridges.add(ks[0])
H=G.copy(); H.remove_edges_from([(E[k][0],E[k][1],k) for k in bridges])
comp={v:c for c,cc in enumerate(nx.connected_components(H)) for v in cc}
blkE=[('bridge',k) if k in bridges else comp[a] for k,(a,b) in enumerate(E)]
nblocks=len({c for c in comp.values()})
I=np.array([e[0] for e in E]); J=np.array([e[1] for e in E])
def solve(mask,law,inj,x0=None):
    Ii,Jj,ww=I[mask],J[mask],w[mask]
    def obj(t):
        th=np.r_[0.0,t]; s=th[Ii]-th[Jj]
        if law=='dc': v=0.5*ww*s**2; g=ww*s
        elif law=='ac': v=ww*(1-np.cos(s)); g=ww*np.sin(s)
        else: v=(2/3)*ww*np.abs(s)**1.5; g=ww*np.sign(s)*np.sqrt(np.abs(s))
        gr=np.zeros(n); np.add.at(gr,Ii,g); np.add.at(gr,Jj,-g); gr-=inj
        return v.sum()-inj@th, gr[1:]
    r=minimize(obj,np.zeros(n-1) if x0 is None else x0,jac=True,method='L-BFGS-B',options={'gtol':1e-12,'ftol':1e-15,'maxiter':50000,'maxcor':30})
    th=np.r_[0.0,r.x]; s=th[Ii]-th[Jj]
    f=ww*s if law=='dc' else (ww*np.sin(s) if law=='ac' else ww*np.sign(s)*np.sqrt(np.abs(s)))
    return f,np.abs(s).max(),r.x
print(f"branches {len(E)}, bridges {len(bridges)}, blocks {nblocks} (sizes: {sorted([len(c) for c in nx.connected_components(H)],reverse=True)[:5]}...)")
for law,scale in [('dc',1.0),('ac',0.2),('gas',1.0)]:
    inj=p*scale; full=np.ones(len(E),bool)
    x0=solve(full,'dc',inj)[2] if law=='ac' else None
    f0,m0,xb=solve(full,law,inj,x0)
    outs=0; worst_out=0; inblock_changed=[]; maxang=m0
    for k in range(len(E)):
        if k in bridges: continue
        mask=full.copy(); mask[k]=False
        Gk=nx.MultiGraph(); Gk.add_nodes_from(range(n)); Gk.add_edges_from([E[j] for j in range(len(E)) if mask[j]])
        if not nx.is_connected(Gk): continue
        x1=solve(mask,'dc',inj)[2] if law=='ac' else None
        f1,m1,_=solve(mask,law,inj,x1); maxang=max(maxang,m1); outs+=1
        d=np.abs(f1-f0[mask]); ids=np.where(mask)[0]
        outside=[d[i] for i,j in enumerate(ids) if blkE[j]!=blkE[k]]
        inside=[d[i] for i,j in enumerate(ids) if blkE[j]==blkE[k]]
        worst_out=max(worst_out,max(outside) if outside else 0)
        if inside: inblock_changed.append(np.mean(np.array(inside)>1e-6))
    extra=f", largest angle difference {np.degrees(maxang):.0f} deg" if law=='ac' else ""
    print(f"{law}: {outs} outages; largest flow change outside the outage's block {worst_out:.1e}; "
          f"share of same-block lines that changed (mean) {np.mean(inblock_changed):.3f}{extra}")
