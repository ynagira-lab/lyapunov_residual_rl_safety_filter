"""Frozen neural Lyapunov: sampled LQR/RL/filter limits. No training."""
import argparse, csv, os
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_neural_lyapunov import ResidualV
from system import ROOT, CHECKPOINT_PATH, load_controller, load_checkpoint, nonlinear_term_np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--quick',action='store_true')
    p.add_argument('--checkpoint',type=Path,default=CHECKPOINT_PATH)
    a=p.parse_args()
    out=ROOT/'results'/('quick' if a.quick else 'recomputed')/'new_neural_safety_filter'
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    ck=load_checkpoint(a.checkpoint)
    P=np.asarray(ck['P'],float); model=ResidualV(P); model.load_state_dict(ck['state_dict']); model.eval()
    controller=load_controller()
    A,B,K=controller.A,controller.B,controller.K; residual=controller.centered_residual_policy_np; nonlinear=nonlinear_term_np
    eig,Q=np.linalg.eigh(P); T=(Q/np.sqrt(eig))@Q.T; cap=900.; tol=1e-8
    names=['LQR','RL','SF']; rows=[]
    # Cache the fixed origin derivative, exactly the same frozen model as Step 5.
    z=torch.zeros((1,2),dtype=torch.float64,requires_grad=True); g0=model.net(z); j=torch.autograd.grad(g0.sum(),z)[0].detach(); g0=g0.detach()
    def V(x):
        with torch.no_grad():
            t=torch.as_tensor(x,dtype=torch.float64); h=model.net(t).flatten()-g0.flatten()-(t*j).sum(1)
            return ((t@model.P*t).sum(1)+h.square()).numpy()
    def dynamics(x):
        du=np.asarray(residual(x),float).reshape(-1); u=-(x@K.T)[:,0]; d=nonlinear(x); ax=x@A.T
        def y(lam,ids): return ax[ids]+(u[ids]+lam*du[ids])[:,None]*B[:,0]+d[ids]
        return y
    def evaluate(x,n,limit=np.inf,full=False):
        v=V(x); req=.05*np.sum(x*x,1); y=dynamics(x); ids=np.arange(len(x)); m0=V(y(0,ids))-v+req; m1=V(y(1,ids))-v+req
        if not np.isfinite(np.column_stack((v,m0,m1))).all(): raise RuntimeError('nonfinite endpoint')
        lam=np.where(m1<=tol,1.,np.nan)
        # For limit search, states at or above an already observed SF violation cannot lower its V.
        todo=np.flatnonzero((m1>tol)&(v<limit))
        if full: todo=np.flatnonzero(m1>tol)
        for k in range(n-1,0,-1):
            if not len(todo): break
            m=V(y(k/n,todo))-v[todo]+req[todo]
            if not np.isfinite(m).all(): raise RuntimeError('nonfinite lambda margin')
            ok=m<=tol; lam[todo[ok]]=k/n; todo=todo[~ok]
        lam[todo[m0[todo]<=tol]]=0.
        bad=np.column_stack((m0>tol,m1>tol,(~np.isfinite(lam))&(v<limit)))
        return v,bad,lam,y,m0,m1
    def polar(nt,nq,phase=.5,origin=False):
        q=np.geomspace(1e-16,1,nq) if origin else (np.arange(nq)+phase)*cap/nq
        chunk=max(1,8192//nq)
        for a0 in range(0,nt,chunk):
            ang=(np.arange(a0,min(nt,a0+chunk))+phase)*2*np.pi/nt
            r,t=np.meshgrid(np.sqrt(q),ang); yield np.column_stack(((r*np.cos(t)).ravel(),(r*np.sin(t)).ravel()))@T.T
    def write(name,data):
        with (out/name).open('w',newline='',encoding='utf8') as fp:
            w=csv.DictWriter(fp,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    def run_search(n,levels):
        best=np.full(3,np.inf); loc=np.full((3,2),np.nan)
        def scan(batches,stage):
            count=0
            for x in batches:
                v,b,_,_,_,_=evaluate(x,n,best[2]); count+=len(x)
                for k in range(3):
                    ix=np.flatnonzero(b[:,k]);
                    if len(ix):
                        i=ix[np.argmin(v[ix])]
                        if v[i]<best[k]: best[k]=v[i]; loc[k]=x[i]
            for k,name in enumerate(names): rows.append(dict(stage=stage,lambda_intervals=n,method=name,points=count,c_violation=best[k],x1=loc[k,0],x2=loc[k,1]))
            print(n,stage,best,flush=True)
        for nt,nq in levels: scan(polar(nt,nq),f'polar_{nt}_{nq}')
        scan(polar(720 if a.quick else 2880,200,origin=True),'origin')
        for width in [.2,.02,.002]:
            centers=loc.copy()
            def local():
                for center in centers:
                    if not np.isfinite(center).all(): continue
                    u=np.linspace(-width,width,101 if a.quick else 201); xx,yy=np.meshgrid(u,u); z=center+np.column_stack((xx.ravel(),yy.ravel()))
                    for i in range(0,len(z),8192): yield z[i:i+8192]
            scan(local(),f'local_{width}')
        return best,loc
    # Repeat from scratch for each lambda resolution: coarse infeasibility is not a valid fine-grid bound.
    levels=[(180,250)] if a.quick else [(720,1000),(1440,2000),(2880,4000)]
    for n in ([20,100] if a.quick else [100,1000]): best,loc=run_search(n,levels)
    write('new_neural_sf_search.csv',rows)
    if not np.isfinite(best).all() or np.any(best>=cap): raise RuntimeError('No covered limit: increase search cap before reporting areas')
    c=.99*best; nt,nq=levels[-1]; count=np.zeros(3,int); bad=np.zeros(3,int); escape=np.zeros(3,int); corrected=np.zeros(3,int); minlam=np.full(3,np.inf); maxm=np.full(3,-np.inf); maxe=np.full(3,-np.inf)
    def check(batches,area=False):
        for x in batches:
            v=V(x); inside=v[:,None]<=c
            if area: count[:]+=inside.sum(0)
            ids=np.flatnonzero(inside.any(1)); x=x[ids]; inside=inside[ids]
            if not len(x): continue
            v,b,l,y,_,_=evaluate(x,n,full=True); req=.05*np.sum(x*x,1)
            for k in range(3):
                ix=np.flatnonzero(inside[:,k]); lam=np.full(len(ix),float(k)) if k<2 else l[ix]
                bad[k]+=np.sum(b[ix,k]); ok=np.isfinite(lam); ix=ix[ok]; lam=lam[ok]
                if not len(ix): continue
                w=V(y(lam,ix)); m=w-v[ix]+req[ix]; escape[k]+=np.sum(w>c[k]); maxm[k]=max(maxm[k],m.max()); maxe[k]=max(maxe[k],(w-c[k]).max()); minlam[k]=min(minlam[k],lam.min())
                if k==2: corrected[k]+=np.sum(lam<1)
    check(polar(nt,nq,.23),True); check(polar(720 if a.quick else 1440,220,.23,True)); check([np.zeros((1,2))])
    area=count*np.pi*cap/np.sqrt(np.linalg.det(P))/(nt*nq)
    metrics=[dict(method=name,c_violation=best[k],c_eval=c[k],area=area[k],x1=loc[k,0],x2=loc[k,1],margin_violations=bad[k],invariance_violations=escape[k],corrected_inside=corrected[k],min_lambda=minlam[k],max_margin=maxm[k],max_Vnext_minus_c=maxe[k],area_points=nt*nq,lambda_intervals=n,quick=a.quick) for k,name in enumerate(names)]
    write('new_neural_sf_metrics.csv',metrics)
    curves=[]; fig,axs=plt.subplots(1,3,figsize=(13,4)); ls=np.linspace(0,1,1001)
    for k,ax in enumerate(axs):
        for scale in [.99,1,1.01]:
            x=np.repeat(loc[k:k+1]*scale,len(ls),axis=0); y=dynamics(x); m=V(y(ls,np.arange(len(x))))-V(x)+.05*np.sum(x*x,1); ax.plot(ls,m,label=str(scale)); curves.extend(dict(method=names[k],scale=scale,lam=l,margin=mm) for l,mm in zip(ls,m))
        ax.axhline(0,color='k'); ax.set(title=names[k],xlabel='lambda',ylabel='margin'); ax.legend()
    fig.tight_layout(); fig.savefig(out/'new_neural_sf_margin_curves.png',dpi=180); plt.close(fig); write('new_neural_sf_margin_curves.csv',curves)
    u=np.linspace(-np.sqrt(cap),np.sqrt(cap),501); xx,yy=np.meshgrid(u,u); x=np.column_stack((xx.ravel(),yy.ravel()))@T.T; v=np.concatenate([V(x[i:i+8192]) for i in range(0,len(x),8192)])
    fig,ax=plt.subplots(figsize=(7,7));
    for k,color in enumerate(['tab:blue','tab:orange','tab:green']):
        ax.contour(x[:,0].reshape(xx.shape),x[:,1].reshape(xx.shape),v.reshape(xx.shape),levels=[c[k]],colors=[color]); ax.plot([],[],color=color,label=f'{names[k]}: {area[k]:.3f}'); ax.scatter(*loc[k],marker='x',color=color)
    ax.set(xlabel='x1',ylabel='x2',aspect='equal'); ax.legend(); fig.tight_layout(); fig.savefig(out/'new_neural_sf_sublevels.png',dpi=180); plt.close(fig)
    print(metrics,flush=True)
    if np.any(bad) or np.any(escape): print('WARNING: validation failed; do not adopt areas.')
if __name__=='__main__': main()
