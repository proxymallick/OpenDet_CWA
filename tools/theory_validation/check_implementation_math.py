"""Read-only manuscript audit: real loss modules and independent derivations.
Run with the isolated torch 2.0.1 / GeomLoss 0.2.5 environment.
"""
import ast
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from geomloss import SamplesLoss
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[2]
torch.set_num_threads(1)
torch.manual_seed(71)
torch.set_default_dtype(torch.float64)

def emit(name, **data):
    print(json.dumps(dict(check=name, **data)), flush=True)

def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

anchor = load('real_anchor', 'opendet2/modeling/losses/anchor_loss.py')
ic = load('real_ic', 'opendet2/modeling/losses/instance_contrastive_loss.py')
up = load('real_up', 'opendet2/modeling/losses/unknown_probability_loss.py')

# Execute the actual head forward body without importing Detectron2.
tree = ast.parse((ROOT / 'opendet2/modeling/roi_heads/fast_rcnn.py').read_text())
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OpenDetFastRCNNOutputLayers')
forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
ns = {'torch': torch}
exec(compile(ast.Module(body=[forward], type_ignores=[]), '<actual-head-forward>', 'exec'), ns)
D = 82
linear = torch.nn.utils.spectral_norm(torch.nn.Linear(D, D, bias=False))
with torch.no_grad():
    linear.weight_orig.copy_(torch.diag(torch.linspace(1., 2., D)))
    linear.weight_u.zero_(); linear.weight_u[-1] = 1
    linear.weight_v.zero_(); linear.weight_v[-1] = 1
linear.eval()
dummy = SimpleNamespace(cls_score=linear, bbox_pred=torch.nn.Identity(), encoder=torch.nn.Identity(), scale=20., use_spectral_norm=True)
features = torch.eye(D)[:2]
L, _, _ = ns['forward'](dummy, features)
true_cos = 20 * torch.nn.functional.normalize(features, dim=1) @ torch.nn.functional.normalize(linear.weight_orig, dim=1).T
normed_input = features / (features.norm(dim=1, keepdim=True) + 1e-5)
spectral_pred = 20 * normed_input @ (linear.weight_orig / 2).T
emit('actual_head_hook', first_logit=float(L[0,0]), manuscript_cosine=float(true_cos[0,0]), spectral_formula_max_error=float((L-spectral_pred).abs().max()), effective_row_norm_min=float(linear.weight.norm(dim=1).min()), effective_row_norm_max=float(linear.weight.norm(dim=1).max()), effective_spectral_norm=float(torch.linalg.matrix_norm(linear.weight,2)))
emit('radius_feasibility_if_SN_norm_one', anchor_norm=5*math.sqrt(D), delta=10*math.sqrt(2), required_r_below=5*math.sqrt(2), radius_lower_bound=5*math.sqrt(D)-20, max_effective_spectral_norm_for_impossibility=(5*math.sqrt(D)-5*math.sqrt(2))/20)

# Finite-step contraction and real CFL's extra masking.
z = torch.tensor([[1.,0.]], requires_grad=True)
bank = torch.tensor([[.5,0.],[.2,1.],[-.3,2.]])
labels = torch.tensor([0]); bl = torch.tensor([0,0,1]); tau=.5
fn = ic.ICLoss(num_known_classes=20,tau=tau)
actual = fn(z,labels,bank,bl,None,None)
ga = torch.autograd.grad(actual,z)[0]
scores = z.detach() @ bank.T/tau
raw_gradient = (scores.softmax(dim=1)@bank-bank[:2].mean(dim=0))/tau
eligible = (scores!=scores.max(dim=1,keepdim=True).values)[0]
bp=bank[eligible]; lp=bl[eligible]
masked_gradient=((z.detach()@bp.T/tau).softmax(dim=1)@bp-bp[lp==0].mean(dim=0))/tau
mu = bp[lp==0].mean(dim=0); eta=.01
change = ((z.detach()-eta*ga-mu)**2).sum()-((z.detach()-mu)**2).sum()
expansion = -2*eta*((z.detach()-mu)*ga).sum()+eta**2*(ga**2).sum()
emit('CFL', actual_loss=float(actual), actual_gradient=ga.tolist(), unmasked_gradient=raw_gradient.tolist(), masked_formula_error=float((ga-masked_gradient).abs().max()), contraction_identity_error=float(abs(change-expansion)), removed_bank_indices=torch.where(~eligible)[0].tolist())
zb=torch.tensor([[1.,0.],[-1.,0.]],requires_grad=True)
batch_loss=fn(zb,torch.tensor([0,1]),bank,bl,None,None)
emit('CFL_zero_positive_row', value=float(batch_loss), requires_grad=batch_loss.requires_grad, explanation='One row loses its only positive after argmax removal; whole batch returns detached zero.')

# Full UPL agreement with the original output index, foreground AND background.
us=torch.randn(6,D,requires_grad=True)
ul=torch.tensor([0,19,4,81,81,81])
uf=up.UPLoss(num_classes=81,topk=3,alpha=1.)
uv=uf(us,ul)
ug=torch.autograd.grad(uv,us)[0]
ref=us.new_tensor(0.)
for row,gt in zip(us,ul):
    keep=torch.arange(D)!=gt
    masked=row[keep]
    target=(torch.arange(D)[keep]==80).nonzero().item()
    w=(row.softmax(0)[gt]*(1-row.softmax(0)[gt])).detach()
    ref=ref-w*masked.log_softmax(0)[target]/6
rg=torch.autograd.grad(ref,us)[0]
emit('UPL', value_error=float(abs(uv-ref)), gradient_error=float((ug-rg).abs().max()), targeted_original_columns=[torch.where(g<0)[0].tolist() for g in ug], ground_truth_gradients=ug[torch.arange(6),ul].tolist())

# The exact geometric identity versus the actual tensorized cost floor.
sl=SamplesLoss('sinkhorn',p=1,blur=.1,scaling=.5,backend='tensorized')
for displacement in [5., .00005, .00015]:
    x=torch.tensor([[[0.,0.]]],requires_grad=True)
    y=torch.tensor([[[displacement,0.]]])
    value=sl(x,y)
    g=torch.autograd.grad(value.sum(),x)[0]
    emit('GeomLoss_Dirac', distance=displacement, value=float(value), expected_clamped_debiased=max(displacement,1e-4)-1e-4, gradient=g.tolist())

# CWA numerical/logical details at the configured D, including real multipliers.
am=anchor.AnchorwCrossEntropyLoss(num_classes=81,class_specific=False,loss_weight=.1,anchor_weight=.017)
am.anchors=am.anchors.to(torch.float64)
lz=torch.randn(3,D,requires_grad=True); yl=torch.tensor([0,5,81])
_,broadcast=am.euclideanDistance(lz)
legacy=am(lz,yl)
aa=am.anchors.detach()
direct=torch.cdist(lz,aa).mean(dim=1)
ag=torch.autograd.grad(broadcast[:,0].sum(),lz,retain_graph=True)[0]
dg=torch.autograd.grad(direct.sum(),lz,retain_graph=True)[0]
emit('CWA_default', logits_shape=list(lz.shape), expanded_shape=[3,D,D], broadcast_shape=list(broadcast.shape), column_variation=float((broadcast-broadcast[:,:1]).abs().max()), gradient_difference_from_mean_all_anchor_distance=float((ag-dg).abs().max()), proposal_independent_value_offset=(broadcast[:,0]-direct).tolist(), final_head_loss=float(.1*legacy), effective_mean_coefficient=.1*.1*.017)
am.class_specific=True
cs=am.classSpecificDistances(lz)
emit('CWA_current_class_specific', shape=list(cs.shape), euclidean_error=float((cs-torch.cdist(lz,aa)[:,:81]).abs().max()))
try:
    am(torch.randn(3,81),torch.tensor([0,1,81]))
except Exception as e:
    emit('RetinaNet_CWA_dimension', error=type(e).__name__+': '+str(e))
try:
    fn(torch.randn(2,128),torch.tensor([0,1]),torch.randn(4,128),torch.tensor([0,0,1,1]))
except Exception as e:
    emit('RetinaNet_ICLoss_arity', error=type(e).__name__+': '+str(e))

# CE lower-bound chain, including a strict equality test and degenerate case.
K=5; rho=1.7; scale=2.3
simplex=torch.eye(K)-torch.ones(K,K)/K
simplex=torch.nn.functional.normalize(simplex,dim=1)
fv=rho*simplex.repeat_interleave(3,dim=0)
W=scale*simplex; yy=torch.arange(K).repeat_interleave(3)
ce=torch.nn.functional.cross_entropy(fv@W.T,yy)
bound=torch.log1p((K-1)*torch.exp(-math.sqrt(K)*rho*W.norm()/(K-1)))
emit('CE_equality', loss=float(ce), bound=float(bound), error=float(abs(ce-bound)), zero_weights_equal_logK=float(torch.nn.functional.cross_entropy(fv@torch.zeros_like(W).T,yy)), logK=math.log(K))

# Independent converged log-Sinkhorn reference, ideal Euclidean cost.
def ot(x,y,eps):
    a=np.ones(len(x))/len(x); b=np.ones(len(y))/len(y)
    C=np.linalg.norm(x[:,None,:]-y[None,:,:],axis=-1)
    f=np.zeros(len(a)); g=np.zeros(len(b))
    for it in range(50000):
        f=-eps*logsumexp(np.log(b)[None,:]+(g[None,:]-C)/eps,axis=1)
        g=-eps*logsumexp(np.log(a)[:,None]+(f[:,None]-C)/eps,axis=0)
        T=a[:,None]*b[None,:]*np.exp((f[:,None]+g[None,:]-C)/eps)
        residual=max(np.max(abs(T.sum(1)-a)),np.max(abs(T.sum(0)-b)))
        if residual<1e-12: break
    val=np.sum(T*C)+eps*np.sum(T*np.log(np.maximum(T/(a[:,None]*b[None,:]),1e-300)))
    return val,T,residual

def sink_ref(x,y,eps):
    cross,T,r=ot(x,y,eps); xx,Tx,rx=ot(x,x,eps); yy,_,ry=ot(y,y,eps)
    dxy=x[:,None,:]-y[None,:,:]; dxx=x[:,None,:]-x[None,:,:]
    unitxy=dxy/np.maximum(np.linalg.norm(dxy,axis=-1,keepdims=True),1e-100)
    unitxx=dxx/np.maximum(np.linalg.norm(dxx,axis=-1,keepdims=True),1e-100)
    gradient=(T[:,:,None]*unitxy).sum(1)-(Tx[:,:,None]*unitxx).sum(1)
    return cross-.5*xx-.5*yy,gradient,max(r,rx,ry)

x=np.array([[0.,0.],[.7,.2],[1.2,-.1]])
y=np.array([[.2,.4],[.9,-.2],[1.4,.3]])
rv,rg,res=sink_ref(x,y,.1)
step=1e-5; fd=np.empty_like(x)
for i in range(len(x)):
    for j in range(2):
        xp=x.copy(); xm=x.copy(); xp[i,j]+=step; xm[i,j]-=step
        fd[i,j]=(sink_ref(xp,y,.1)[0]-sink_ref(xm,y,.1)[0])/(2*step)
emit('exact_Sinkhorn_envelope', value=rv, marginal_residual=res, gradient_vs_finite_difference_max_error=float(np.max(abs(rg-fd))))
for scaling in [.5,.99]:
    func=SamplesLoss('sinkhorn',p=1,blur=.1,scaling=scaling,backend='tensorized',diameter=2.)
    xt=torch.tensor(x,requires_grad=True); yt=torch.tensor(y)
    gv=func(xt,yt); gg=torch.autograd.grad(gv,xt)[0].detach().numpy()
    local_fd=np.empty_like(x)
    for i in range(len(x)):
        for j in range(2):
            xp=x.copy(); xm=x.copy(); xp[i,j]+=step; xm[i,j]-=step
            local_fd[i,j]=(float(func(torch.tensor(xp),yt))-float(func(torch.tensor(xm),yt)))/(2*step)
    emit('GeomLoss_finite_iterations', scaling=scaling, value=float(gv), value_error_vs_ideal=abs(float(gv)-rv), gradient_error_vs_converged=float(np.max(abs(gg-rg))), gradient_error_vs_own_forward_finite_difference=float(np.max(abs(gg-local_fd))))

# A pooled variance is not a universal sub-Gaussian proxy.
p=.01; t=5.
mgf=(1-p)*math.exp(-p*t)+p*math.exp((1-p)*t)
variance=p*(1-p)
emit('variance_not_subGaussian_proxy', bernoulli_p=p, mgf_at_t5=mgf, claimed_mgf_upper_bound=math.exp(variance*t*t/2), necessary_proxy_at_t5=2*math.log(mgf)/(t*t), actual_variance=variance)
