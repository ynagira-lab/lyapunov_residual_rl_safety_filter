"""Independent sampled validation of the fixed quadratic and neural functions."""
import os, csv, argparse
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_neural_lyapunov import ResidualV
from system import ROOT, CHECKPOINT_PATH, load_controller, load_checkpoint

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--aux-check-only',action='store_true',help='Compare old and intended auxiliary grids without full search; use reference levels')
    ap.add_argument('--checkpoint',type=Path,default=CHECKPOINT_PATH)
    args=ap.parse_args()
    if args.aux_check_only and (args.quick or args.checkpoint.resolve()!=CHECKPOINT_PATH.resolve()):
        ap.error('--aux-check-only uses the supplied checkpoint and reference levels')
    out=ROOT/'results'/('aux_check' if args.aux_check_only else 'quick' if args.quick else 'recomputed')/'neural_reoptimization_validation'
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    ck=load_checkpoint(args.checkpoint)
    P=np.asarray(ck['P'],float); model=ResidualV(P); model.load_state_dict(ck['state_dict']); model.eval()
    controller=load_controller(); f,Pd=controller.closed_loop_np,controller.P
    eig,Q=np.linalg.eigh(P); T=(Q/np.sqrt(eig))@Q.T; det=np.linalg.det(P); cap=900.; tol=1e-8
    def values(x):
        with torch.no_grad(): return model(torch.as_tensor(x,dtype=torch.float64)).detach().numpy()
    def evaluate(x):
        y=np.asarray(f(x),float); q=np.sum((x@P)*x,1); qn=np.sum((y@P)*y,1); v=values(x); vn=values(y); req=.05*np.sum(x*x,1)
        vv=np.column_stack((q,v)); ww=np.column_stack((qn,vn)); mm=ww-vv+req[:,None]
        if not np.isfinite(mm).all() or not np.isfinite(vv).all(): raise RuntimeError('nonfinite evaluation')
        return vv,ww,mm
    def polar(nt,nq,phase=.5,origin=False):
        q=np.geomspace(1e-16,1,nq) if origin else (np.arange(nq)+phase)*cap/nq
        for a in range(0,nt,max(1,8192//nq)):
            ang=(np.arange(a,min(nt,a+max(1,8192//nq)))+phase)*2*np.pi/nt
            r,t=np.meshgrid(np.sqrt(q),ang); yield np.column_stack(( (r*np.cos(t)).ravel(),(r*np.sin(t)).ravel()))@T.T
    def write(name,rows):
        with (out/name).open('w',newline='',encoding='utf8') as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if args.aux_check_only:
        # Diagnose auxiliary samples separately; no full-region or area claim.
        with (ROOT/'results/reference/neural_reoptimization_validation/neural_validation_metrics.csv').open(newline='',encoding='utf-8-sig') as fp:
            ref={r['method']:r for r in csv.DictReader(fp)}
        c=np.array([float(ref[k]['c_eval']) for k in ('quadratic','neural')])
        rows=[]
        for label,origin in [('previous_uniform',False),('intended_near_origin',True)]:
            inside_count=np.zeros(2,int); strict=np.zeros(2,int); bad=np.zeros(2,int); escape=np.zeros(2,int); maxm=np.full(2,-np.inf)
            for x in polar(1440,220,.23,origin=origin):
                v,w,m=evaluate(x); inside=v<=c
                inside_count+=inside.sum(0); strict+=(inside&(m>0)).sum(0)
                bad+=(inside&(m>tol)).sum(0); escape+=(inside&(w>c)).sum(0)
                maxm=np.maximum(maxm,np.max(np.where(inside,m,-np.inf),0))
            for k,name in enumerate(('quadratic','neural')):
                rows.append(dict(grid=label,method=name,c_eval=c[k],inside_points=inside_count[k],margin_violations=bad[k],strict_margin_violations=strict[k],invariance_violations=escape[k],max_margin=maxm[k]))
        write('auxiliary_grid_comparison.csv',rows)
        for r in rows: print(r,flush=True)
        print('Auxiliary diagnostic only; original reference CSV and model unchanged.')
        return
    best=np.full(2,np.inf); loc=np.full((2,2),np.nan); margins=np.full(2,np.nan); rows=[]
    def search(batches,stage):
        cv=np.full(2,np.inf); xx=np.full((2,2),np.nan); mm0=np.full(2,np.nan); count=0; strict=np.zeros(2,int)
        for x in batches:
            v,w,m=evaluate(x); count+=len(x); strict+=(m>0).sum(0)
            for k in range(2):
                ids=np.flatnonzero(m[:,k]>tol)
                if len(ids):
                    i=ids[np.argmin(v[ids,k])]
                    if v[i,k]<cv[k]: cv[k]=v[i,k]; xx[k]=x[i]; mm0[k]=m[i,k]
        for k,name in enumerate(['quadratic','neural']):
            if cv[k]<best[k]: best[k]=cv[k]; loc[k]=xx[k]; margins[k]=mm0[k]
            rows.append(dict(stage=stage,method=name,points=count,c_violation=cv[k],x1=xx[k,0],x2=xx[k,1],margin=mm0[k],strict_violations=strict[k],combined_c_violation=best[k]))
        print(stage,cv,best,flush=True)
    levels=[(360,500)] if args.quick else [(720,1000),(1440,2000),(2880,4000)]
    for nt,nq in levels: search(polar(nt,nq),f'polar_{nt}_{nq}')
    search(polar(720 if args.quick else 2880,200,origin=True),'origin')
    # Refine around each detected limiting point, using physical coordinates.
    for width,n in [(0.2,201),(0.02,201),(0.002,201)]:
        centers=loc.copy()
        def local():
            for center in centers:
                if not np.isfinite(center).all(): continue
                u=np.linspace(-width,width,n); a,b=np.meshgrid(u,u); z=center+np.column_stack((a.ravel(),b.ravel()))
                for i in range(0,len(z),8192): yield z[i:i+8192]
        search(local(),f'local_{width}')
    write('neural_validation_search.csv',rows)
    if not np.isfinite(best).all() or np.any(best>=cap): raise RuntimeError('search cap insufficient: cannot exclude outside points')
    c=.99*best
    # Independent shifted polar grid, not used to choose c. Equal-area cells.
    nt,nq=(360,500) if args.quick else (2880,4000)
    count=np.zeros(2,int); bad=np.zeros(2,int); strict=np.zeros(2,int); escape=np.zeros(2,int); maxm=np.full(2,-np.inf); maxe=np.full(2,-np.inf)
    def check(batches,area=False):
        for x in batches:
            v,w,m=evaluate(x); inside=v<=c
            if area: count[:]+=inside.sum(0)
            bad[:]+=(inside&(m>tol)).sum(0); strict[:]+=(inside&(m>0)).sum(0); escape[:]+=(inside&(w>c)).sum(0)
            maxm[:]=np.maximum(maxm,np.max(np.where(inside,m,-np.inf),0)); maxe[:]=np.maximum(maxe,np.max(np.where(inside,w-c,-np.inf),0))
    check(polar(nt,nq,.23),True); check(polar(1440,220,.23,origin=True),False); check([np.zeros((1,2))])
    area=count*np.pi*cap/np.sqrt(det)/(nt*nq)
    result=[]; factors=[]
    for k,name in enumerate(['quadratic','neural']):
        result.append(dict(method=name,c_violation=best[k],c_eval=c[k],area=area[k],x1=loc[k,0],x2=loc[k,1],margin=margins[k],margin_violations=bad[k],strict_margin_violations=strict[k],invariance_violations=escape[k],max_margin=maxm[k],max_Vnext_minus_c=maxe[k],area_points=nt*nq,domain_limited=False,quick=args.quick))
        for scale in [.99,1,1.01]:
            x=loc[k:k+1]*scale; v,w,m=evaluate(x); factors.append(dict(limiting_method=name,scale=scale,x1=x[0,0],x2=x[0,1],quadratic_margin=m[0,0],neural_margin=m[0,1],delta_correction=m[0,1]-m[0,0],quadratic_V=v[0,0],neural_V=v[0,1]))
    write('neural_validation_metrics.csv',result); write('neural_validation_factors.csv',factors)
    u=np.linspace(-np.sqrt(cap),np.sqrt(cap),601); a,b=np.meshgrid(u,u); z=np.column_stack((a.ravel(),b.ravel()))@T.T; v=np.concatenate([values(z[i:i+8192]) for i in range(0,len(z),8192)])
    fig,ax=plt.subplots(figsize=(7,7)); ax.contour(z[:,0].reshape(a.shape),z[:,1].reshape(a.shape),a*a+b*b,levels=[c[0]],colors=['tab:blue']); ax.contour(z[:,0].reshape(a.shape),z[:,1].reshape(a.shape),v.reshape(a.shape),levels=[c[1]],colors=['tab:orange']); ax.scatter(loc[:,0],loc[:,1],marker='x'); ax.set(xlabel='x1',ylabel='x2',aspect='equal',title='Validated sampled sublevels: quadratic / neural'); fig.tight_layout(); fig.savefig(out/'neural_validation_ellipses.png',dpi=180); plt.close(fig)
    print(result,flush=True); print('Area improvement [%]:',100*(area[1]/area[0]-1),flush=True)
    if np.any(bad) or np.any(escape): print('WARNING: independent validation failed; do not adopt these areas.',flush=True)
if __name__=='__main__': main()
