import numpy as np

def simulate(seed=42,n_items=1000,n_agents=60,prior=0.5,truthful_acc=0.8,frac_truthful=0.5,frac_random=0.3,frac_biased=0.2,biased_one_prob=0.8):
    rng=np.random.RandomState(seed)
    y=(rng.rand(n_items)<prior).astype(int)
    t_count=int(n_agents*frac_truthful)
    r_count=int(n_agents*frac_random)
    b_count=n_agents-t_count-r_count
    types=np.array(["truthful"]*t_count+["random"]*r_count+["biased"]*b_count)
    rng.shuffle(types)
    reports=np.zeros((n_items,n_agents),dtype=int)
    for j in range(n_agents):
        tp=types[j]
        if tp=="truthful":
            flip=rng.rand(n_items)<(1-truthful_acc)
            reports[:,j]=np.where(flip,1-y,y)
        elif tp=="random":
            reports[:,j]=(rng.rand(n_items)<prior).astype(int)
        else:
            reports[:,j]=(rng.rand(n_items)<biased_one_prob).astype(int)
    freq=np.bincount(reports.reshape(-1),minlength=2).astype(float)
    freq=freq/np.maximum(freq.sum(),1.0)
    freq=np.clip(freq,1e-6,1.0)
    peers=np.zeros_like(reports)
    for i in range(n_items):
        peers[i]=rng.permutation(n_agents)
    payoff=np.zeros(n_agents,dtype=float)
    for i in range(n_items):
        for j in range(n_agents):
            rj=reports[i,j]
            rk=reports[i,peers[i,j]]
            s=1.0/freq[rj] if rj==rk else 0.0
            payoff[j]+=s
    payoff=payoff/n_items
    mv=(reports.sum(axis=1)>= (n_agents/2)).astype(int)
    mv_acc=float(np.mean(mv==y))
    w=payoff-payoff.min()+1e-6
    w=w/np.maximum(w.sum(),1e-12)
    score0=(reports==0).astype(float)@w
    score1=(reports==1).astype(float)@w
    wv=(score1>score0).astype(int)
    wv_acc=float(np.mean(wv==y))
    by_type={}
    for tp in ["truthful","random","biased"]:
        idx=np.where(types==tp)[0]
        if idx.size==0:
            by_type[tp]=None
        else:
            by_type[tp]=float(payoff[idx].mean())
    return {"mv_acc":mv_acc,"wv_acc":wv_acc,"payoff_truthful":by_type["truthful"],"payoff_random":by_type["random"],"payoff_biased":by_type["biased"],"freq0":float(freq[0]),"freq1":float(freq[1])},reports,y,types,payoff

def sweep_truthful_acc(seed=42,accs=(0.6,0.65,0.7,0.75,0.8,0.85,0.9),**kw):
    xs=[]
    mv=[]
    wv=[]
    tpay=[]
    rpay=[]
    for a in accs:
        m,_,_,_,_=simulate(seed=seed,truthful_acc=a,**kw)
        xs.append(a)
        mv.append(m["mv_acc"])
        wv.append(m["wv_acc"])
        tpay.append(m["payoff_truthful"])
        rpay.append(m["payoff_random"])
    return np.array(xs),np.array(mv),np.array(wv),np.array(tpay),np.array(rpay)
