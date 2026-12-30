"""Optional neural Lyapunov training; article uses the supplied frozen checkpoint."""
import argparse, csv, time, os, copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from system import ROOT, load_controller
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class ResidualV(nn.Module):
    def __init__(self,P):
        super().__init__(); self.register_buffer('P',torch.as_tensor(P,dtype=torch.float64))
        self.net=nn.Sequential(nn.Linear(2,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1)).double()
        with torch.no_grad(): self.net[-1].weight.mul_(.1); self.net[-1].bias.zero_()
    def forward(self,x):
        with torch.enable_grad():
            z=torch.zeros((1,2),dtype=x.dtype,device=x.device,requires_grad=True)
            g0=self.net(z); j=torch.autograd.grad(g0.sum(),z,create_graph=self.training)[0]
            h=self.net(x).flatten()-g0.flatten()-(x*j).sum(1)
            return (x@self.P*x).sum(1)+h.square()

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=5000); ap.add_argument('--seconds',type=float,default=7200); ap.add_argument('--eval-every',type=int,default=250); args=ap.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    controller=load_controller(); f,Pd=controller.closed_loop_np,controller.P
    t=np.deg2rad(8.816); R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    P=np.sqrt(np.linalg.det(Pd))*R@np.diag(np.exp([1.8712,-1.8712]))@R.T
    eig,Q=np.linalg.eigh(P); T=(Q/np.sqrt(eig))@Q.T
    c_ref=399.12400539487015; area_ref=718.6464312736503; cap=900.; tol=1e-8
    out=ROOT/'results/recomputed/neural_training'; out.mkdir(parents=True,exist_ok=True)
    def tensor(x): return torch.as_tensor(x,dtype=torch.float64)
    def states(q,ang): return np.column_stack((np.sqrt(q)*np.cos(ang),np.sqrt(q)*np.sin(ang)))@T.T
    # Equal-area polar cells; separate deterministic validation grid, plus near-origin probes.
    nq,nt=500,720; q=(np.arange(nq)+.5)*cap/nq; ang=(np.arange(nt)+.5)*2*np.pi/nt
    qq,tt=np.meshgrid(q,ang); X=states(qq.ravel(),tt.ravel()); n_area=len(X)
    qr,tr=np.meshgrid(np.geomspace(1e-12,1,100),ang); X=np.vstack((X,states(qr.ravel(),tr.ravel())))
    Y=np.asarray(f(X),float); req=.05*np.sum(X*X,axis=1); cell=np.pi*cap/np.sqrt(np.linalg.det(P))/n_area
    def evaluate(model):
        vv=[]; mm=[]
        if model is not None: model.eval()
        for i in range(0,len(X),8192):
            x=X[i:i+8192]; y=Y[i:i+8192]
            if model is None: v=np.sum((x@P)*x,1); w=np.sum((y@P)*y,1)
            else:
                v=model(tensor(x)).detach().numpy(); w=model(tensor(y)).detach().numpy()
            vv.append(v); mm.append(w-v+req[i:i+len(x)])
        v=np.concatenate(vv); m=np.concatenate(mm)
        if not np.isfinite(v).all() or not np.isfinite(m).all(): raise RuntimeError('nonfinite evaluation')
        bad=np.flatnonzero(m>tol); cv=float(v[bad].min()) if len(bad) else np.inf
        c=.99*min(cv,cap); inside=v<=c
        return dict(area=float(inside[:n_area].sum()*cell),c_eval=c,c_violation=cv,domain_limited=bool(cv>=cap),violations_inside=int(np.sum(inside&(m>tol))))
    baseline=evaluate(None); print('Matched sampled baseline:',baseline,flush=True)
    rows=[]; best=baseline['area']; best_state=None; best_record=dict(baseline,seed=-1,step=0); start=time.monotonic()
    def write(name,records):
        with (out/name).open('w',newline='',encoding='utf-8') as fp:
            w=csv.DictWriter(fp,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    for seed in (0,1,2):
        if time.monotonic()-start>=args.seconds: break
        torch.manual_seed(seed); rng=np.random.default_rng(seed); model=ResidualV(P)
        raw_c=nn.Parameter(tensor(np.log(c_ref/(cap-c_ref)))); opt=torch.optim.Adam(list(model.parameters())+[raw_c],lr=.001)
        for step in range(1,args.steps+1):
            if time.monotonic()-start>=args.seconds: break
            model.train(); n=4096; counts=[1229,2048,819]; ranges=[(0,.8*c_ref),(.8*c_ref,1.2*c_ref),(1.2*c_ref,cap)]
            qs=np.concatenate([rng.uniform(lo,hi,k) for k,(lo,hi) in zip(counts,ranges)])
            # Importance weights restore uniform area measure despite oversampling boundary.
            iw=tensor(np.concatenate([np.full(k,(hi-lo)/cap*n/k) for k,(lo,hi) in zip(counts,ranges)]))
            xnp=states(qs,rng.uniform(0,2*np.pi,n)); x=tensor(xnp); y=tensor(np.asarray(f(xnp),float)); c=cap*torch.sigmoid(raw_c)
            v=model(x); m=model(y)-v+.05*x.square().sum(1); w=torch.sigmoid((c-v)/2.)
            area_hat=(iw*w).mean()*np.pi*cap/np.sqrt(np.linalg.det(P))
            # Dimensionless margin penalty; fixed weight, no adaptive hyperparameter search.
            dec=(iw*w*torch.relu(m).square()).mean(); loss=-area_hat/area_ref+100.*dec
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(list(model.parameters())+[raw_c],10.); opt.step()
            if step==1 or step%args.eval_every==0 or step==args.steps:
                r=evaluate(model); row=dict(seed=seed,step=step,loss=float(loss.detach()),train_c=float(c.detach()),train_area=float(area_hat.detach()),dec_loss=float(dec.detach()),elapsed=time.monotonic()-start,**r); rows.append(row); write('neural_reoptimization_history.csv',rows); print(row,flush=True)
                if not r['domain_limited'] and r['violations_inside']==0 and r['area']>best:
                    best=r['area']; best_state=copy.deepcopy(model.state_dict()); best_record=dict(r,seed=seed,step=step)
                    torch.save({'state_dict':best_state,'P':P.tolist(),'c_eval':r['c_eval'],'seed':seed,'step':step},out/'neural_reoptimization_best.pt')
    # Always save a usable baseline fallback, explicitly marked.
    if best_state is None:
        model=ResidualV(P); model.net[-1].weight.data.zero_(); model.net[-1].bias.data.zero_(); best_state=model.state_dict()
        torch.save({'state_dict':best_state,'P':P.tolist(),'c_eval':baseline['c_eval'],'seed':-1,'step':0},out/'neural_reoptimization_best.pt')
    model=ResidualV(P); model.load_state_dict(best_state); model.eval()
    write('neural_reoptimization_summary.csv',[dict(method='quadratic',**baseline,seed=-1,step=0),dict(method='selected',**best_record)])
    if rows:
        fig,ax=plt.subplots(figsize=(8,4))
        for seed in (0,1,2):
            rr=[r for r in rows if r['seed']==seed]; ax.plot([r['step'] for r in rr],[r['area'] for r in rr],label=str(seed))
        ax.axhline(baseline['area'],color='k',ls='--',label='matched baseline'); ax.set(xlabel='update',ylabel='sampled area');ax.legend();fig.tight_layout();fig.savefig(out/'neural_reoptimization_history.png',dpi=180);plt.close(fig)
    # Plot contours in equal-area coordinates mapped back to physical states.
    u=np.linspace(-np.sqrt(cap),np.sqrt(cap),401); a,b=np.meshgrid(u,u); Z=np.column_stack((a.ravel(),b.ravel()))@T.T
    v=np.concatenate([model(tensor(Z[i:i+8192])).detach().numpy() for i in range(0,len(Z),8192)])
    fig,ax=plt.subplots(figsize=(7,6)); ax.contour(Z[:,0].reshape(a.shape),Z[:,1].reshape(a.shape),(a*a+b*b),levels=[baseline['c_eval']],colors=['tab:blue']); ax.contour(Z[:,0].reshape(a.shape),Z[:,1].reshape(a.shape),v.reshape(a.shape),levels=[best_record['c_eval']],colors=['tab:orange']); ax.set(xlabel='x1',ylabel='x2',aspect='equal',title='Quadratic (blue), selected (orange)');fig.tight_layout();fig.savefig(out/'neural_reoptimization_ellipses.png',dpi=180);plt.close(fig)
    print('Selected:',best_record,'reference high-resolution area:',area_ref,flush=True)
if __name__=='__main__': main()
