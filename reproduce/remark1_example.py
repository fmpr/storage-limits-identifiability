"""Supplement A.6: the example of Remark 1 (one node, one outlet edge, H = 2, rho = 1, kappa = 0), in exact arithmetic.

Usage:  python reproduce/remark1_example.py

Solves the executor's programme for the two plans of the example by enumerating active sets over the rationals,
prints the held rows, multipliers, actions and levels, the first action's derivative with respect to the plan on
each piece, and the plans with the same first action (the free branch 2 t0 + t1 = 17 and the ceiling branch t0 = 4).
"""
from fractions import Fraction as Fr
from itertools import combinations
# one node, one outlet edge, H=2, rho=1, kappa=0, s0=5, forecasts (0,7), sbar=10, abar=5
# y=(a0,a1); s1=5-a0, s2=12-a0-a1. f = (s1-t0)^2+(s2-t1)^2+a0^2+a1^2 = 1/2 y'Qy + g'y + const
Q=[[Fr(6),Fr(2)],[Fr(2),Fr(4)]]   # Hessian: d2f/da0^2 = 2+2+2, d2/da0da1 = 2, d2/da1^2 = 2+2
def g(t0,t1): # gradient at y=0: d/da0 = -2(5-t0)-2(12-t1), d/da1 = -2(12-t1)
    return [-2*(5-t0)-2*(12-t1), -2*(12-t1)]
# constraints C y <= d
C=[([-1,0],0,'a0>=0'),([1,0],5,'a0<=5'),([0,-1],0,'a1>=0'),([0,1],5,'a1<=5'),
   ([1,0],5,'s1>=0'),([-1,0],5,'s1<=10'),([1,1],12,'s2>=0'),([-1,-1],-2,'s2<=10')]
def solve(lin,rows):
    # KKT: Q y + lin + C_A' lam = 0, C_A y = d_A. Solve linear system exactly (Gauss).
    n=2+len(rows); A=[[Fr(0)]*(n+1) for _ in range(n)]
    for i in range(2):
        for j in range(2): A[i][j]=Q[i][j]
        for k,r in enumerate(rows): A[i][2+k]=Fr(C[r][0][i])
        A[i][n]=-lin[i]
    for k,r in enumerate(rows):
        A[2+k][0]=Fr(C[r][0][0]); A[2+k][1]=Fr(C[r][0][1]); A[2+k][n]=Fr(C[r][1])
    for c in range(n):
        p=next((i for i in range(c,n) if A[i][c]!=0),None)
        if p is None: return None
        A[c],A[p]=A[p],A[c]
        for i in range(n):
            if i!=c and A[i][c]!=0:
                f=A[i][c]/A[c][c]; A[i]=[a-f*b for a,b in zip(A[i],A[c])]
    x=[A[i][n]/A[i][i] for i in range(n)]
    return x[:2],x[2:]
def qp(t0,t1):
    sols=[]
    for k in range(3):
        for rows in combinations(range(len(C)),k):
            r=solve(g(t0,t1),rows)
            if r is None: continue
            y,lam=r
            if all(C[i][0][0]*y[0]+C[i][0][1]*y[1]<=C[i][1] for i in range(len(C))) and all(l>=0 for l in lam):
                sols.append((rows,y,lam))
    return sols
for th in [(Fr(5),Fr(7)),(Fr(4),Fr(19,2))]:
    for rows,y,lam in qp(*th):
        tight=[C[i][2] for i in range(len(C)) if C[i][0][0]*y[0]+C[i][0][1]*y[1]==C[i][1]]
        print('plan',tuple(map(str,th)),'held',[C[i][2] for i in rows],'lam',[str(l) for l in lam],'y',[str(v) for v in y],
              'levels',str(5-y[0]),str(12-y[0]-y[1]),'tight',tight)
# Jacobian of a0 on each piece, exact: difference quotient is exact on an affine piece
for th in [(Fr(5),Fr(7)),(Fr(4),Fr(19,2))]:
    a=qp(*th)[0][1][0]; e=Fr(1,1000)
    print('plan',tuple(map(str,th)),'da0/dtheta =',[str((qp(th[0]+e,th[1])[0][1][0]-a)/e),str((qp(th[0],th[1]+e)[0][1][0]-a)/e)])
# set of plans with a0=1 near these plans: free branch 2t0+t1=17 (t1<=9), ceiling branch t0=4 (t1>=9)
for t1 in [Fr(7),Fr(8),Fr(9),Fr(19,2),Fr(11)]:
    for t0 in [Fr(17)/2-t1/2, Fr(4)]:
        s=qp(t0,t1)[0]; print('t=(%s,%s) a0=%s held=%s'%(t0,t1,s[1][0],[C[i][2] for i in s[0]]))
