import argparse, json, os
import numpy as np
import matplotlib.pyplot as plt
from .sim import simulate, sweep_truthful_acc

p=argparse.ArgumentParser()
p.add_argument("cmd",choices=["reproduce","plot"])
p.add_argument("--seed",type=int,default=42)
p.add_argument("--items",type=int,default=1000)
p.add_argument("--agents",type=int,default=60)
p.add_argument("--prior",type=float,default=0.5)
p.add_argument("--tacc",type=float,default=0.8)
p.add_argument("--tfrac",type=float,default=0.5)
p.add_argument("--rfrac",type=float,default=0.3)
p.add_argument("--bfrac",type=float,default=0.2)
p.add_argument("--bprob",type=float,default=0.8)
a=p.parse_args()

if a.cmd=="reproduce":
    m,_,_,types,payoff=simulate(seed=a.seed,n_items=a.items,n_agents=a.agents,prior=a.prior,truthful_acc=a.tacc,frac_truthful=a.tfrac,frac_random=a.rfrac,frac_biased=a.bfrac,biased_one_prob=a.bprob)
    print(json.dumps(m,indent=2))
else:
    os.makedirs("outputs",exist_ok=True)
    m,_,_,types,payoff=simulate(seed=a.seed,n_items=a.items,n_agents=a.agents,prior=a.prior,truthful_acc=a.tacc,frac_truthful=a.tfrac,frac_random=a.rfrac,frac_biased=a.bfrac,biased_one_prob=a.bprob)
    names=["truthful","random","biased"]
    vals=[m["payoff_truthful"],m["payoff_random"],m["payoff_biased"]]
    fig1=plt.figure()
    plt.bar(names,vals)
    plt.ylabel("avg payoff")
    plt.title("average payoff by agent type")
    fig1.savefig("outputs/payoff_by_type.png",bbox_inches="tight",dpi=160)
    xs,mv,wv,tpay,rpay=sweep_truthful_acc(seed=a.seed,prior=a.prior,frac_truthful=a.tfrac,frac_random=a.rfrac,frac_biased=a.bfrac,biased_one_prob=a.bprob,n_items=a.items,n_agents=a.agents)
    fig2=plt.figure()
    plt.plot(xs,mv,label="majority vote acc")
    plt.plot(xs,wv,label="weighted vote acc")
    plt.xlabel("truthful accuracy")
    plt.ylabel("dataset accuracy")
    plt.legend()
    plt.title("accuracy vs truthful accuracy")
    fig2.savefig("outputs/accuracy_vs_truthful.png",bbox_inches="tight",dpi=160)
    print(json.dumps(m,indent=2))
