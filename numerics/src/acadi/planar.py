"""Kac-Ward partition function on embedded *zero-field* planar Ising graphs.

For directed bonds a=(i,j), b=(j,k), k!=i, set
T[a,b] = exp(i turn(a,b)/2)*tanh(J[j,k]); Z = 2^n prod cosh J * sqrt(det(I-T)).
Our public adapter requires straight-line crossing-free embedding; no fields.
Returns numerical float64, not rigorous interval certified arithmetic.
"""
import time
import numpy as np
import networkx as nx
from dataclasses import dataclass
from .solvers import InferenceResult


def _crosses(a,b,c,d,eps=1e-9):
    a,b,c,d=map(lambda x:np.asarray(x,float),(a,b,c,d))
    def area(x,y,z):
        u=y-x;v=z-x
        return u[0]*v[1]-u[1]*v[0]
    p,q=area(a,b,c),area(a,b,d)
    r,s=area(c,d,a),area(c,d,b)
    return p*q < -eps and r*s < -eps


def planar_logz_kw(model):
    start=time.perf_counter()
    if np.max(np.abs(model.fields))>1e-13:raise ValueError('Kac-Ward adapter requires zero fields')
    if model.positions is None or np.shape(model.positions)!=(model.n,2):raise ValueError('Need planar straight-line embedding')
    G=nx.Graph();G.add_nodes_from(range(model.n))
    for i,j,_ in model.edges:G.add_edge(i,j)
    if not nx.check_planarity(G)[0]:raise ValueError('Graph is not planar')
    # A graph may be planar but its provided straight-line embedding crossed: reject it.
    for k,(i,j,_) in enumerate(model.edges):
        if np.all(model.positions[i]==model.positions[j]):raise ValueError('Coincident endpoints')
        for u,v,_ in model.edges[k+1:]:
            if len({i,j,u,v})<4:continue
            if _crosses(model.positions[i],model.positions[j],model.positions[u],model.positions[v]):
                raise ValueError('Given drawing crosses')
    directed=[]
    for i,j,v in model.edges:
        directed.extend(((i,j,float(v)),(j,i,float(v))))
    m=len(directed)
    if not m:return InferenceResult('kac-ward-zero-field',model.n*np.log(2),np.zeros(model.n),time.perf_counter()-start,'exact_formula_float64',{'directed_edges':0})
    T=np.zeros((m,m),dtype=np.complex128)
    for a,(i,j,v) in enumerate(directed):
        d1=np.asarray(model.positions[j]-model.positions[i],float)
        for b,(u,k,w) in enumerate(directed):
            if j!=u or k==i:continue
            d2=np.asarray(model.positions[k]-model.positions[u],float)
            cross=d1[0]*d2[1]-d1[1]*d2[0]
            turn=np.arctan2(cross,np.dot(d1,d2))
            T[a,b]=np.tanh(w)*np.exp(.5j*turn)
    sign,ld=np.linalg.slogdet(np.eye(m,dtype=complex)-T)
    if abs(abs(sign)-1)>1e-8 or abs(np.angle(sign))>1e-6:raise ArithmeticError('Unexpected determinant phase')
    logz=float(model.n*np.log(2)+sum(np.logaddexp(v,-v)-np.log(2) for _,_,v in model.edges)+.5*ld)
    return InferenceResult('kac-ward-zero-field',logz,np.zeros(model.n),time.perf_counter()-start,'exact_formula_float64',{'directed_edges':m,'determinant_phase':float(np.angle(sign)),'applicability':'planar embedded, zero field'})
