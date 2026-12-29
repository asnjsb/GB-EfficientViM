import torch,os,random,torch.nn.functional as F
def balls(features):
    z=features.reshape(10,10,-1)
    with torch.no_grad():
        distances=torch.cdist(z,z)
        pair=distances.flatten(1).argmax(1)
        i=torch.arange(10,device=z.device)
        side=distances[i,pair//10]<=distances[i,pair%10]
        masks=torch.stack((side,~side),1).float()
        counts=masks.sum(2)
        centers=(masks@z)/counts.clamp_min(1)[...,None]
        between=counts.prod(1)/10*(centers[:,0]-centers[:,1]).square().sum(1)
        total=(z-z.mean(1,keepdim=True)).square().sum((1,2))
        keep=(counts.min(1).values>=2)&(between>.20*total+1e-7)
        m2=side&keep[:,None]
        m=torch.stack((~m2,m2),1).float()
    p=F.normalize(m@z,dim=-1).flatten(0,1)
    return p,m

def direction(a,b,ma,mb,stop):
    count_a=ma.sum(2)
    count_b=mb.sum(2)
    # Only match shared source IDs; never use a same-class ball as negative.
    overlap=(ma@mb.transpose(1,2))/torch.minimum(count_a[:,:,None],count_b[:,None,:]).clamp_min(1)
    sign=overlap*(overlap>.1)
    weights=sign/sign.sum(-1,keepdim=True).clamp_min(1e-8)
    scores=(a@(b.detach() if stop else b).T)/.12
    scores=scores.view(10,2,10,2).masked_fill(count_b[None,None,:,:]==0,-1e4)
    cls=torch.arange(10,device=a.device)
    pos=scores[cls,:,cls,:]
    neg=scores.masked_fill(torch.eye(10,device=a.device,dtype=torch.bool)[:,None,:,None],-1e4)
    logneg=neg.flatten(2).logsumexp(2,keepdim=True)
    return (weights*F.softplus(logneg-pos)).sum()/(count_a>0).sum()

def objective(z,v,kind):
    if kind=='ce':return z.new_zeros(()),z.new_zeros(())
    if kind=='supcon':
        mask=torch.eye(len(z),device=z.device,dtype=torch.bool)
        pos=(v[:,None]==v)&~mask
        lp=(z@z.T/.12).masked_fill(mask,-1e4).log_softmax(1)
        return -(lp*pos).sum()/pos.sum(),z.new_zeros(())
    a,ma=balls(z[:100])
    b,mb=balls(z[100:])
    stop=kind=='stop'
    return .5*(direction(a,b,ma,mb,stop)+direction(b,a,mb,ma,stop)),((ma.sum(2)>0).sum()+(mb.sum(2)>0).sum()).float()/2



mode=os.environ.get('GB_MODE','official')
assert mode in ('ce','ball','official')
class Pairs(torch.utils.data.Sampler):
    def __init__(self,labels):
        self.groups=[[] for _ in range(1000)]
        for i,y in enumerate(labels): self.groups[y].append(i)
        assert min(map(len,self.groups))>=10
        self.n=len(labels)//100
        self.epoch=0
    def set_epoch(self,e): self.epoch=e
    def __len__(self): return 200*self.n
    def __iter__(self):
        rng=random.Random(42+self.epoch)
        for _ in range(self.n):
            ids=[i for g in rng.sample(self.groups,10) for i in rng.sample(g,10)]
            yield from ids+ids
