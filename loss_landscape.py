import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json
from pathlib import Path
OUTPUT = Path(__file__).resolve().parent / 'results'
OUTPUT.mkdir(exist_ok=True)
rng=np.random.default_rng(42)
x=np.linspace(-2,2,120)
y=np.tanh(1.6*x-.35)+rng.normal(0,.04,len(x))
idx=rng.permutation(len(x)); tr,va,te=idx[:80],idx[80:100],idx[100:]
def loss(p, ids=tr):
    return np.mean((np.tanh(p[0]*x[ids]+p[1])-y[ids])**2)
def grad(p, ids):
    h=np.tanh(p[0]*x[ids]+p[1])
    d=2*(h-y[ids])*(1-h*h)
    return np.array([np.mean(d*x[ids]),np.mean(d)])
methods=['GD','SGD','Momentum','RMSProp','Adam']
colors=['#235789','#c44e52','#4c956c','#8c60b7','#e69a27']
start=np.array([-1.3,1.1]); eta=.08; steps=300
results={}; paths={}; curves={}
for name in methods:
    p=start.copy(); m=np.zeros(2); v=np.zeros(2); srng=np.random.default_rng(7)
    path=[p.copy()]; l=[loss(p)]
    for t in range(1,steps+1):
        ids=srng.choice(tr,size=1) if name=='SGD' else tr
        g=grad(p,ids)
        if name in ['GD','SGD']: delta=g
        elif name=='Momentum':
            m=.9*m+g; delta=m
        elif name=='RMSProp':
            v=.9*v+.1*g*g; delta=g/(np.sqrt(v)+1e-8)
        else:
            m=.9*m+.1*g; v=.999*v+.001*g*g
            delta=(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        p=p-eta*delta; path.append(p.copy()); l.append(loss(p))
    paths[name]=np.array(path); curves[name]=np.array(l)
    hit=np.flatnonzero(np.array(l)<=.01)
    results[name]={'train':loss(p),'val':loss(p,va),'test':loss(p,te),'first':int(hit[0]) if len(hit) else None,'w':float(p[0]),'b':float(p[1]),'evals':steps*(1 if name=='SGD' else len(tr))}
print(json.dumps({'start':loss(start),'results':results},indent=2))
with open(OUTPUT / 'optimizer_results.json','w') as f:json.dump({'start':loss(start),'results':results},f)
W,B=np.meshgrid(np.linspace(-2.5,5.3,180),np.linspace(-2.5,2.5,180))
Z=np.mean((np.tanh(W[:,:,None]*x[tr]+B[:,:,None])-y[tr])**2,axis=-1)
plt.rcParams.update({'font.size':10,'axes.titlesize':11,'axes.labelsize':10,'font.family':'DejaVu Sans'})
fig=plt.figure(figsize=(7.5,3.5)); ax=fig.add_subplot(121,projection='3d')
ax.plot_surface(W,B,Z,cmap='viridis',alpha=.93,linewidth=0,rstride=3,cstride=3)
ax.set(xlabel='Weight w',ylabel='Bias b',zlabel='MSE',title='3D training-loss landscape'); ax.view_init(27,-62)
ax=fig.add_subplot(122)
z=ax.contourf(W,B,Z,levels=np.geomspace(.001,3.6,24),cmap='viridis'); 
for name,c in zip(methods,colors):
    p=paths[name]; ax.plot(p[:,0],p[:,1],lw=1.4,color=c,label=name); ax.scatter(*p[-1],s=17,color=c,edgecolor='white',linewidth=.4)
ax.scatter(*start,marker='X',s=65,c='white',edgecolor='black',label='Start')
ax.set(xlabel='Weight w',ylabel='Bias b',title='Optimizer trajectories'); ax.legend(loc='upper right',fontsize=7,framealpha=.95); fig.colorbar(z,ax=ax,pad=.02,label='MSE')
fig.subplots_adjust(wspace=.46); fig.savefig(OUTPUT / 'loss_landscape.png',dpi=210,bbox_inches='tight'); plt.close(fig)
fig,ax=plt.subplots(figsize=(7.4,2.65))
for name,c in zip(methods,colors):ax.semilogy(np.arange(steps+1),curves[name],label=name,color=c,lw=1.7)
ax.axhline(.01,color='#888',ls='--',lw=1,label='Target 0.01'); ax.set(xlabel='Parameter-update step',ylabel='Training MSE (log scale)',title='Convergence from the same initial parameters'); ax.grid(alpha=.2); ax.legend(ncol=3,fontsize=8); fig.tight_layout(); fig.savefig(OUTPUT / 'convergence.png',dpi=210); plt.close(fig)

# Reproduce the report's learning-rate comparison using full-batch GD.
rate_results = []
for rate in (0.01, 0.08, 0.50, 1.50):
    p = start.copy()
    history = [loss(p)]
    for _ in range(steps):
        p -= rate * grad(p, tr)
        history.append(loss(p))
    hit = np.flatnonzero(np.array(history) <= 0.01)
    rate_results.append({"learning_rate": rate, "final_training_mse": float(history[-1]),
                         "first_step_below_0.01": int(hit[0]) if len(hit) else None})
with open(OUTPUT / "learning_rate_results.json", "w") as f:
    json.dump(rate_results, f, indent=2)
print("\nLearning-rate comparison:")
print(json.dumps(rate_results, indent=2))
