"""Optional design-stage multiresolution quadratic shape search."""
import os,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from system import ROOT, ALPHA, TOL, load_controller
# Historical baseline matrix is retained only for the design-stage reference.
P_OPT = np.array([[1.9455243755861198, 0.5119394919510585],
                  [0.5119394919510585, 0.6487104758267989]])
def features(x):
    return np.column_stack((x[:,0]**2,2*x[:,0]*x[:,1],x[:,1]**2))
def params(P):
    w,q=np.linalg.eigh(P)
    return .5*np.log(w[1]/w[0]), np.degrees(np.arctan2(q[1,1],q[0,1]))%180
def matrix(rho,theta,scale):
    t=np.radians(theta); q=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    return scale*q@np.diag([np.exp(rho),np.exp(-rho)])@q.T

def main():
    import torch
    torch.set_num_threads(min(4,torch.get_num_threads()))
    controller=load_controller(); f,D=controller.closed_loop_np,controller.P
    D=np.asarray(D,float); det=np.linalg.det(D); scale=np.sqrt(det)
    old=np.array(P_OPT,float,copy=True);old*=np.sqrt(det/np.linalg.det(old))
    out=ROOT/'results/recomputed/quadratic_shape_search';out.mkdir(parents=True,exist_ok=True)
    t=np.arange(720)*2*np.pi/720
    r=np.unique(np.r_[np.geomspace(1e-5,.1,35),np.linspace(.1,1,181),np.linspace(1,30,581),np.linspace(30,60,151)])
    x=np.stack((np.cos(t)[:,None]*r,np.sin(t)[:,None]*r),axis=-1).reshape(-1,2)
    a,b=np.meshgrid(np.arange(.20,.32001,.0005),np.arange(-.31,-.18999,.0005))
    x=np.vstack((x,np.column_stack((a.ravel(),b.ravel()))))
    fx=np.concatenate([np.asarray(f(x[i:i+8192]),float) for i in range(0,len(x),8192)])
    if not np.isfinite(fx).all():raise RuntimeError('Nonfinite dynamics')
    X=features(x); M=features(fx)-X; penalty=ALPHA*np.sum(x*x,axis=1)
    X=np.ascontiguousarray(X.T); M=np.ascontiguousarray(M.T)
    cache={};rows=[];history=[]
    def evaluate(rho,theta,stage,P=None):
        theta=theta%180; key=(round(float(rho),10),round(float(theta),10))
        if key in cache:return cache[key]
        if P is None:P=matrix(rho,theta,scale)
        p=[P[0,0],P[0,1],P[1,1]]
        m=M[0]*p[0]+M[1]*p[1]+M[2]*p[2]+penalty
        ids=np.flatnonzero(m>TOL)
        c=area=x1=x2=margin=np.nan
        if len(ids):
            v=X[0,ids]*p[0]+X[1,ids]*p[1]+X[2,ids]*p[2];j=ids[np.argmin(v)];c=float(v.min());area=.99*np.pi*c/scale;x1,x2=x[j];margin=m[j]
        d=dict(stage=stage,rho=rho,theta_deg=theta,area_099=area,c_violation=c,x1=x1,x2=x2,margin=margin,P11=p[0],P12=p[1],P22=p[2],det_P=np.linalg.det(P))
        rows.append(d);cache[key]=d;return d
    def score(d):return d['area_099'] if np.isfinite(d['area_099']) else -np.inf
    refs=[evaluate(*params(D),'DARE',D),evaluate(*params(old),'scaled_old',old),evaluate(1.9,10,'step2')]
    print('References:',refs,flush=True)
    if not np.isclose(refs[0]['area_099'],368.512133247,rtol=.002) or not np.isclose(refs[2]['area_099'],621.836327,rtol=.002):raise RuntimeError('Step 2 reference mismatch; check controller and samples')
    def record(stage):
        best=max(rows,key=score);history.append(dict(best,stage=stage));print(stage,len(rows),best,flush=True);return best
    record('initial')
    # Broader fine search around the nonzero region, not only the previous winner.
    for rho in np.arange(.7,2.6001,.05):
        for angle in np.arange(0,30.0001,1.):evaluate(rho,angle,'regional')
    best=record('regional')
    # Keep separated high-scoring seeds to reduce single-basin dependence.
    seeds=[]
    for d in sorted(rows,key=score,reverse=True):
        if all(abs(d['rho']-s['rho'])>.08 or abs(d['theta_deg']-s['theta_deg'])>1.5 for s in seeds):seeds.append(d)
        if len(seeds)==4:break
    for k,s in enumerate(seeds):
        for dr,dt,n in [(.01,.2,5),(.002,.04,5),(.0004,.008,5)]:
            rr,tt=s['rho'],s['theta_deg']; candidates=[s]
            for i in range(-n,n+1):
                for j in range(-n,n+1):
                    if rr+i*dr>=0:candidates.append(evaluate(rr+i*dr,tt+j*dt,f'local_{k}_{dr}'))
            s=max(candidates,key=score)
        record(f'local_{k}')
    best=max(rows,key=score)
    def save(name,data):
        with (out/name).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    save('optimized_shape_search_metrics.csv',rows)
    save('optimized_shape_search_summary.csv',refs+[dict(best,stage='best_sampled')])
    save('optimized_shape_search_history.csv',history)
    fig,ax=plt.subplots(figsize=(9,6));valid=[d for d in rows if np.isfinite(d['area_099'])];im=ax.scatter([d['theta_deg'] for d in valid],[d['rho'] for d in valid],c=[d['area_099'] for d in valid],s=12);fig.colorbar(im,ax=ax,label='Sampled limit area');ax.scatter(best['theta_deg'],best['rho'],marker='*',c='red',s=130,label='Best');ax.scatter(refs[0]['theta_deg'],refs[0]['rho'],facecolors='white',edgecolors='black',label='DARE');ax.set(xlabel='Major eigenvector angle of P [deg]',ylabel='rho');ax.legend();fig.tight_layout();fig.savefig(out/'optimized_shape_search.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots();ang=np.linspace(0,2*np.pi,721);u=np.column_stack((np.cos(ang),np.sin(ang)))
    for d in refs+[dict(best,stage='best_sampled')]:
        P=np.array([[d['P11'],d['P12']],[d['P12'],d['P22']]]);z=u*np.sqrt(.99*d['c_violation']/np.einsum('ni,ij,nj->n',u,P,u))[:,None];ax.plot(z[:,0],z[:,1],label=f"{d['stage']}: {d['area_099']:.2f}")
    ax.set_aspect('equal');ax.set(xlabel='x1',ylabel='x2');ax.grid();ax.legend();fig.tight_layout();fig.savefig(out/'optimized_shape_search_ellipses.png',dpi=180);plt.close(fig)
    print('Best sampled:',best,'improvement over DARE [%]',100*(score(best)/score(refs[0])-1),flush=True)
    print('Finite search only; independent state-space validation required in Step 4.')
if __name__=='__main__':main()
