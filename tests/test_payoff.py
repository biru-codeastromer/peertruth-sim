from pts.sim import simulate
import numpy as np

def test_truthful_beats_random_basic():
    m,_,_,_,_=simulate(seed=123,n_items=800,n_agents=60,prior=0.5,truthful_acc=0.8,frac_truthful=0.5,frac_random=0.3,frac_biased=0.2,biased_one_prob=0.8)
    assert m["payoff_truthful"]>=m["payoff_random"]-1e-6

def test_weighted_not_worse_than_majority():
    m,_,_,_,_=simulate(seed=7,n_items=800,n_agents=60,prior=0.5,truthful_acc=0.8,frac_truthful=0.5,frac_random=0.3,frac_biased=0.2,biased_one_prob=0.8)
    assert m["wv_acc"]>=m["mv_acc"]-1e-6
