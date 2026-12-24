"""Checks for notes/2026-12-24-theory-and-experiments.md. Random synthetic embeddings only, no trained model.

Run: uv run -q --no-project --with numpy -- python notes/check_binding_levels.py

k colours are assigned to k shapes by a permutation. Score matrix M[p, q] = <f(p), g(q)> over all k! x k! pairs.
1. Projects M onto the irreducible representations of S_k for embeddings built from t-subsets of objects ("order t").
2. k = 2: the sign x sign component equals H.
3. Cosine of two independent random directions, by dimension d.
4. d = 1 orders every two-object swap correctly, d = 2 ranks every scene's own caption first (with almost no margin).
"""
import itertools

import numpy as np

rng=np.random.default_rng(0)
def parts(n,m=None):
    m=m or n
    if n==0: yield (); return
    for i in range(min(n,m),0,-1):
        for r in parts(n-i,i): yield (i,)+r
def cyc(p):
    s=set();c=[]
    for i in range(len(p)):
        if i not in s:
            j=i;l=0
            while j not in s: s.add(j);j=p[j];l+=1
            c.append(l)
    return tuple(sorted(c,reverse=True))
from functools import lru_cache
@lru_cache(None)
def chi(lam,mu):  # Murnaghan-Nakayama via beta numbers
    if not mu: return 1 if sum(lam)==0 else 0
    r=mu[0]; L=len(lam); b=[lam[i]+L-1-i for i in range(L)]; t=0
    for i,x in enumerate(b):
        y=x-r
        if y>=0 and y not in b:
            sg=(-1)**sum(1 for z in b if y<z<x)
            nb=sorted(b[:i]+b[i+1:]+[y],reverse=True)
            nl=tuple(nb[j]-(L-1-j) for j in range(L))
            t+=sg*chi(nl,mu[1:])
    return t
def projs(k):
    P=list(itertools.permutations(range(k))); n=len(P); out={}
    inv=lambda p: tuple(np.argsort(p)); mul=lambda a,b: tuple(a[b[i]] for i in range(k))
    C=[[cyc(mul(inv(p),q)) for q in P] for p in P]
    for lam in parts(k):
        d=chi(lam,(1,)*k); out[lam]=(d,np.array([[d*chi(lam,c)/n for c in r] for r in C]))
    return P,out
def emb(P,k,d,order):
    # order t: sum over t-subsets of objects of a random vector for that joint assignment
    tab={}; E=np.zeros((len(P),d))
    for i,p in enumerate(P):
        for S in itertools.combinations(range(k),order):
            key=(S,tuple(p[s] for s in S))
            if key not in tab: tab[key]=rng.normal(size=d)
            E[i]+=tab[key]
    return E
for k in (2,3,4):
    P,Pr=projs(k)
    assert np.allclose(sum(p for _,p in Pr.values()),np.eye(len(P)))
    for order in range(0,k):
        for d in (4,512,4096):
            f=emb(P,k,d,order) if order else np.tile(rng.normal(size=d),(len(P),1))
            g=emb(P,k,d,order) if order else np.tile(rng.normal(size=d),(len(P),1))
            M=f@f.T if order else f@g.T
            e={l:np.linalg.norm(p@M@p)**2 for l,(_,p) in Pr.items()}
            tot=np.linalg.norm(M)**2
            print(k,'order',order,'d',d,'rank',np.linalg.matrix_rank(M),{str(l):(round(float(v/tot),3) if v/tot>1e-12 else 0) for l,v in e.items()})
    print('dims^2',{l:dd*dd for l,(dd,_) in Pr.items()})
# k=2: sign x sign block equals H ; unaligned towers: E[H]=0 and |cos| ~ d^-1/2 at every d
M=rng.normal(size=(2,2)); a,b,c,dd=M.ravel(); H=(a-b-c+dd)/2; s=np.array([1,-1])/np.sqrt(2); print('H',H,'sign-sign',s@M@s)
for d in (64,512,768,1280,8192):
    u=rng.normal(size=(4000,d));v=rng.normal(size=(4000,d)); c=(u*v).sum(1)/np.linalg.norm(u,axis=1)/np.linalg.norm(v,axis=1)
    print('d',d,'mean cos %.4f mean|cos| %.4f 1/sqrt(d) %.4f'%(c.mean(),abs(c).mean(),d**-.5))
# d=1 gives H>0 for every swap; d=2 on the unit circle gives strict on every pair of scenes (no margin)
pa=np.arange(1,7.);qs=np.arange(1,7.)**1.0; ok=True; sc=[]
for a1,a2 in itertools.combinations(range(6),2):
    for s1,s2 in itertools.permutations(range(6),2):
        x=pa[a1]*qs[s1]+pa[a2]*qs[s2]; y=pa[a1]*qs[s2]+pa[a2]*qs[s1]; ok&=((x-y)**2/2>0)
print('d=1 all H>0:',ok)
n=6*6*25//2; th=np.linspace(0,2*np.pi,n,endpoint=False); G=np.cos(th[:,None]-th[None]); print('d=2 strict on all',n,'scenes:',bool((np.diag(G)[:,None]>G+0*np.eye(n)-2*np.eye(n)).all()),'smallest margin %.1e'%(1-np.cos(th[1])))
