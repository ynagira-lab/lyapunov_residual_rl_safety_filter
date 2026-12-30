"""Optional design-stage validation of the fixed quadratic candidate."""
import os,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from system import ROOT, ALPHA, load_controller
BATCH=8192

def main():
    import torch
    torch.set_num_threads(min(4,torch.get_num_threads()))
    controller=load_controller(); f,D=controller.closed_loop_np,controller.P
    D=np.asarray(D,float); scale=np.sqrt(np.linalg.det(D))
    t=np.deg2rad(8.816); Q=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    P=scale*Q@np.diag(np.exp([1.8712,-1.8712]))@Q.T
    np.testing.assert_allclose(P,[[11.074364869318348,1.6759122495070657],[1.6759122495070657,.528514642677139]],rtol=1e-7)
    out=ROOT/'results/recomputed/quadratic_shape_validation';out.mkdir(parents=True,exist_ok=True)
    factor=.99*np.pi/scale; w,q=np.linalg.eigh(P); T=(q/np.sqrt(w))@q.T
    def V(x):return np.einsum('ni,ij,nj->n',x,P,x)
    def ev(x):
        y=np.asarray(f(x),float); v=V(x); vy=V(y); m=vy-v+ALPHA*np.sum(x*x,axis=1)
        if not np.isfinite(m).all():raise RuntimeError('Nonfinite margin')
        return v,vy,m
    def save(name,rows):
        with (out/name).open('w',newline='') as fp:
            wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    # Finite difference diagnostic: sensitivity to step size, not exact Jacobian proof.
    linear=[]
    for h in [1e-2,1e-3,1e-4,1e-5,1e-6]:
        J=((np.asarray(f(h*np.eye(2)),float)-np.asarray(f(-h*np.eye(2)),float))/(2*h)).T
        M=J.T@P@J-P+ALPHA*np.eye(2); e=np.linalg.eigvalsh(M)
        linear.append(dict(h=h,J11=J[0,0],J12=J[0,1],J21=J[1,0],J22=J[1,1],eig_min=e[0],eig_max=e[1]))
    save('optimized_shape_linearization.csv',linear);print(linear,flush=True)
    tols=[0.,1e-8]; best=[(np.inf,np.full(2,np.nan),np.nan) for _ in tols]; rows=[]; boundaries=[]
    def update(b,x,v,m):
        for k,tol in enumerate(tols):
            ids=np.flatnonzero((m>tol)&(v>0))
            if len(ids):
                j=ids[np.argmin(v[ids])]
                if v[j]<b[k][0]:b[k]=(float(v[j]),x[j].copy(),float(m[j]))
    def consume(x,b):
        for i in range(0,len(x),BATCH):
            z=x[i:i+BATCH];v,_,m=ev(z);update(b,z,v,m)
    def record(stage,b,nt=0,nr=0):
        for tol,(c,x,m) in zip(tols,b):rows.append(dict(stage=stage,tol=tol,n_theta=nt,n_radial=nr,c_violation=c,area_099=factor*c,x1=x[0],x2=x[1],margin=m))
        save('optimized_shape_validation_metrics.csv',rows);print(rows[-2:],flush=True)
    def polar(nt,radii,b,refine=False):
        angles=np.arange(nt)*2*np.pi/nt
        for i in range(0,nt,8):
            a=angles[i:i+8]; rr,tt=np.meshgrid(radii,a);x=np.stack((rr*np.cos(tt),rr*np.sin(tt)),axis=-1).reshape(-1,2)@T.T
            vals=[ev(x[j:j+BATCH]) for j in range(0,len(x),BATCH)];v=np.concatenate([z[0] for z in vals]);m=np.concatenate([z[2] for z in vals]);update(b,x,v,m)
            if refine:
                for k,tol in enumerate(tols):
                    bad=m.reshape(rr.shape)>tol; has=bad.any(axis=1); idx=bad.argmax(axis=1)[has]
                    if not len(idx):continue
                    hi=radii[idx];lo=radii[np.maximum(idx-1,0)];ang=a[has];u=np.column_stack((np.cos(ang),np.sin(ang)))@T.T
                    for _ in range(25):
                        mid=(hi+lo)/2; flag=ev(u*mid[:,None])[2]>tol;hi=np.where(flag,mid,hi);lo=np.where(flag,lo,mid)
                    z=u*hi[:,None];v,_,mm=ev(z);update(b,z,v,mm)
    polar(2880,np.geomspace(1e-5,1,500),best);record('origin',best,2880,500)
    for nt,nr in [(720,1000),(1440,2000),(2880,4000)]:
        radii=np.unique(np.r_[np.geomspace(1e-5,1,300),np.linspace(1,np.sqrt(600),nr+1)])
        polar(nt,radii,best,True);record('polar',best,nt,nr)
    def cart(R,h,b):
        a=np.linspace(-R,R,round(2*R/h)+1);n=len(a)
        for i in range(0,n*n,BATCH):
            j,k=np.divmod(np.arange(i,min(i+BATCH,n*n)),n);consume(np.column_stack((a[k],a[j])),b)
    for R,h in [(.5,.001),(1,.002),(2,.005)]:cart(R,h,best)
    record('local_cartesian',best)
    for R in [2,5,10,20,30,40,50]:
        b=[(np.inf,np.full(2,np.nan),np.nan) for _ in tols];cart(R,.05,b)
        cb=R**2/np.max(np.diag(np.linalg.inv(P)))
        for k,tol in enumerate(tols):
            c=b[k][0]; boundaries.append(dict(R=R,h=.05,tol=tol,c_boundary=cb,c_violation=c,area_099=factor*min(cb,c),limiter='boundary' if cb<=c else 'violation'))
            if c<best[k][0]:best[k]=b[k]
        save('optimized_shape_validation_boundary.csv',boundaries)
    record('combined',best)
    # Independent interior samples in each final ellipse, including its boundary.
    checks=[]
    for tol,(cv,_,_) in zip(tols,best):
        if not np.isfinite(cv):continue
        c=.99*cv; count=bad=bad_strict=escape=0; maxm=-np.inf; maxescape=-np.inf
        radii=np.unique(np.r_[0,np.geomspace(1e-5,min(1,np.sqrt(c)),200),np.linspace(0,np.sqrt(c),2001)])
        angles=np.arange(2880)*2*np.pi/2880
        for i in range(0,len(angles),8):
            rr,tt=np.meshgrid(radii,angles[i:i+8]);x=np.stack((rr*np.cos(tt),rr*np.sin(tt)),axis=-1).reshape(-1,2)@T.T
            for j in range(0,len(x),BATCH):
                v,vy,m=ev(x[j:j+BATCH]); inside=v<=c+1e-10;vy=vy[inside];m=m[inside];count+=len(m);bad+=np.count_nonzero(m>tol);bad_strict+=np.count_nonzero(m>0);escape+=np.count_nonzero(vy>c+1e-10);maxm=max(maxm,float(m.max()));maxescape=max(maxescape,float((vy-c).max()))
        checks.append(dict(tol=tol,c=c,area_099=factor*cv,points=count,margin_violations=bad,strict_margin_violations=bad_strict,invariance_violations=escape,max_margin=maxm,max_Vnext_minus_c=maxescape))
    if checks:save('optimized_shape_invariance.csv',checks)
    print('Interior checks:',checks,flush=True)
    fig,ax=plt.subplots();
    for tol in tols:
        z=[r for r in boundaries if r['tol']==tol];ax.plot([r['R'] for r in z],[r['area_099'] for r in z],'o-',label=f'tol={tol:g}')
    ax.axhline(719.8858957482175,ls='--',label='Step 3 sampled');ax.set(xlabel='Domain radius R',ylabel='Cartesian estimated area');ax.legend();ax.grid();fig.tight_layout();fig.savefig(out/'optimized_shape_validation_boundary.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots();a=np.linspace(0,2*np.pi,1001);u=np.column_stack((np.cos(a),np.sin(a)))
    for name,M,c in [('DARE',D,.99*206.58150698545765),('Step 3',P,.99*403.8508918016009)]+[(f'Validated tol={tol:g}',P,.99*b[0]) for tol,b in zip(tols,best) if np.isfinite(b[0])]:
        e,q=np.linalg.eigh(M);z=np.sqrt(c)*u@((q/np.sqrt(e))@q.T);ax.plot(*z.T,label=name)
    ax.set(xlabel='x1',ylabel='x2',aspect='equal');ax.legend();ax.grid();fig.tight_layout();fig.savefig(out/'optimized_shape_validation_ellipses.png',dpi=180);plt.close(fig)
    print('Finite sampling only. If interior violations occur, do not accept the candidate; refine and repeat.')
if __name__=='__main__':main()
