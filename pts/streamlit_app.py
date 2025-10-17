import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from pts.sim import simulate, sweep_truthful_acc

st.set_page_config(page_title="PeerTruth-Sim",page_icon="🧮",layout="centered")

st.title("PeerTruth-Sim")
st.markdown("""
This application simulates a crowdsourcing environment to test the effectiveness of a peer-prediction incentive mechanism. The simulation includes three types of agents:
- **Truthful Agents**: These agents provide honest labels with a certain accuracy.
- **Random Agents**: These agents provide labels randomly, based on the class prior.
- **Biased Agents**: These agents have a bias towards reporting a specific class label.
The goal is to see if the peer-prediction mechanism can successfully reward truthful agents more than others, and how that impacts the overall accuracy of the aggregated labels.
""")

seed=st.sidebar.number_input("seed",value=42,step=1, help="The random seed for reproducibility.")
n_items=st.sidebar.number_input("items",value=1000,step=100, help="The number of items to be labeled.")
n_agents=st.sidebar.number_input("agents",value=60,step=5, help="The number of agents in the simulation.")
prior=st.sidebar.slider("class prior P(y=1)",min_value=0.05,max_value=0.95,value=0.5,step=0.05, help="The prior probability of an item belonging to class 1.")
tacc=st.sidebar.slider("truthful accuracy",min_value=0.55,max_value=0.95,value=0.8,step=0.05, help="The accuracy of the truthful agents.")
tfrac=st.sidebar.slider("fraction truthful",min_value=0.1,max_value=0.9,value=0.5,step=0.05, help="The fraction of agents who are truthful.")
rfrac=st.sidebar.slider("fraction random",min_value=0.0,max_value=0.8,value=0.3,step=0.05, help="The fraction of agents who provide random labels.")
bfrac=1.0-tfrac-rfrac
bprob=st.sidebar.slider("biased P(report=1)",min_value=0.1,max_value=0.9,value=0.8,step=0.05, help="The probability that a biased agent will report a label of 1.")

if tfrac+rfrac>1.0:
    st.error("tfrac + rfrac must be ≤ 1.0")
else:
    if st.button("run"):
        m,_,_,types,payoff=simulate(seed=seed,n_items=int(n_items),n_agents=int(n_agents),prior=float(prior),truthful_acc=float(tacc),frac_truthful=float(tfrac),frac_random=float(rfrac),frac_biased=float(bfrac),biased_one_prob=float(bprob))
        st.subheader("metrics")
        st.json(m)
        names_all=["truthful","random","biased"]
        vals_raw=[m["payoff_truthful"],m["payoff_random"],m["payoff_biased"]]
        names=[n for n,v in zip(names_all,vals_raw) if v is not None]
        vals=[float(v) for v in vals_raw if v is not None]
        fig1=plt.figure()
        plt.bar(names,vals)
        plt.ylabel("avg payoff")
        plt.title("average payoff by agent type")
        st.pyplot(fig1)
        xs,mv,wv,tpay,rpay=sweep_truthful_acc(seed=seed,prior=float(prior),frac_truthful=float(tfrac),frac_random=float(rfrac),frac_biased=float(bfrac),biased_one_prob=float(bprob),n_items=int(n_items),n_agents=int(n_agents))
        fig2=plt.figure()
        plt.plot(xs,mv,label="majority vote acc")
        plt.plot(xs,wv,label="weighted vote acc")
        plt.xlabel("truthful accuracy")
        plt.ylabel("dataset accuracy")
        plt.legend()
        plt.title("accuracy vs truthful accuracy")
        st.pyplot(fig2)
        st.caption("weighted vote uses agent weights derived from peer-truth scores")
    else:
        st.info("set parameters and click run")