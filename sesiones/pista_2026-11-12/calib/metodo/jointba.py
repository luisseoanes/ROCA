"""Ajuste de haces conjunto de las dos cámaras en coordenadas de pista."""
import cv2,numpy as np,json,sys
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
S=sys.argv[1]; F=S+"/frames"; C0=np.array([960.,540.]); FL0=713.0
LET={"A":(0,0),"B":(20,-10),"H":(34,10)}
signs={"L":{"A":(857,622),"B":(322,651),"H":(1693,613)},"S":{"A":(1012,661),"B":(593,662)}}
raw=json.load(open(F+"/wall_lines_raw.json"))
def clean(pts,thr=2.5):
    p=np.array(pts,float); best=None; rng=np.random.default_rng(0)
    for _ in range(400):
        s=p[rng.choice(len(p),3,replace=False)]; c=np.polyfit(s[:,0],s[:,1],2); inl=np.abs(np.polyval(c,p[:,0])-p[:,1])<thr
        if best is None or inl.sum()>best.sum(): best=inl
    return p[best]
walls={"L":{k:clean(raw["luis"][k]) for k in ["far","left","right"]},"S":{k:clean(raw["santi"][k]) for k in ["far","left","right"]}}
rel=np.load(S+"/rel.npz"); prel=rel["p"]
ties=json.load(open(F+"/ties.json")); uL=[np.array(ties["luis"])]; uS=[np.array(ties["santi"])]; w=[np.full(len(ties["luis"]),2.0)]
d=np.load(S+"/u/pairs.npz"); sub=np.arange(0,len(d["L"]),max(1,len(d["L"])//4000))
uL.append(d["L"][sub]); uS.append(d["S"][sub]); w.append(np.ones(len(sub)))
uL=np.vstack(uL).astype(float); uS=np.vstack(uS).astype(float); w=np.concatenate(w); NP=len(uL)
def proj(X,rv,tv,f,k1):
    Xc=X@cv2.Rodrigues(rv)[0].T+tv; x=Xc[:,:2]/Xc[:,2:3]; r2=(x**2).sum(1,keepdims=True); return x*(1+k1*r2)*f+C0
def undist(u,f,k1):
    x=(u-C0)/f
    for _ in range(10): r2=(x**2).sum(1,keepdims=True); x=((u-C0)/f)/(1+k1*r2)
    return x
def tri(cL,cS,uL,uS):
    PL=np.hstack([cv2.Rodrigues(cL[0])[0],cL[1][:,None]]); PS=np.hstack([cv2.Rodrigues(cS[0])[0],cS[1][:,None]])
    X=cv2.triangulatePoints(PL,PS,undist(uL,cL[2],cL[3]).T,undist(uS,cS[2],cS[3]).T); return (X[:3]/X[3]).T
# layout of params: [fL,k1L,rvL(3),tvL(3), fS,k1S,rvS(3),tvS(3), h] + X(3NP) + wall s
wl=[(c,k,walls[c][k]) for c in "LS" for k in ["far","left"]]
NW=sum(len(v) for _,_,v in wl); NG=17
def unpack(x):
    return x[0],x[1],x[2:5],x[5:8],x[8],x[9],x[10:13],x[13:16],x[16],x[NG:NG+3*NP].reshape(-1,3),x[NG+3*NP:]
def wall_X(k,s):
    n=len(s); z=np.zeros(n)
    return {"far":np.c_[z,s,z],"left":np.c_[s,-10+z,z],"right":np.c_[s,10+z,z]}[k]
def res(x,use_pts=True):
    fL,k1L,rvL,tvL,fS,k1S,rvS,tvS,h,X,ws=unpack(x)
    cam={"L":(rvL,tvL,fL,k1L),"S":(rvS,tvS,fS,k1S)}; r=[]
    sw=np.sqrt(w)[:,None]
    r.append(((proj(X,rvL,tvL,fL,k1L)-uL)*sw).ravel()); r.append(((proj(X,rvS,tvS,fS,k1S)-uS)*sw).ravel())
    for c in "LS":
        Xl=np.array([(*LET[l],h) for l in signs[c]]); r.append((proj(Xl,*cam[c])-np.array(list(signs[c].values()))).ravel()*3)
    i=0
    for c,k,v in wl:
        n=len(v); r.append((proj(wall_X(k,ws[i:i+n]),*cam[c])-v).ravel()); i+=n
    r.append([(fL-FL0)/FL0*200, k1L*50, k1S*20, (h-0.8)*2])
    return np.concatenate(r)
def sparsity():
    m=len(res(x0)); J=lil_matrix((m,len(x0)),dtype=int); row=0
    for cam_cols in [list(range(0,8)),list(range(8,16))]:
        for i in range(NP):
            for k in range(2): J[row,cam_cols+list(range(NG+3*i,NG+3*i+3))]=1; row+=1
    for c in "LS":
        cc=list(range(0,8)) if c=="L" else list(range(8,16))
        for _ in range(2*len(signs[c])): J[row,cc+[16]]=1; row+=1
    i=0
    for c,k,v in wl:
        cc=list(range(0,8)) if c=="L" else list(range(8,16))
        for j in range(len(v)):
            for kk in range(2): J[row,cc+[NG+3*NP+i+j]]=1; row+=1
        i+=len(v)
    for j,col in enumerate([0,1,9,16]): J[row+j,col]=1
    return J
# ---- init: Luis pose from single-camera fit, Santi from relative pose with a scale guess
def init_pose(C,target):
    z=np.array(target,float)-C; z/=np.linalg.norm(z); xx=np.cross(z,[0,0,1]); xx/=np.linalg.norm(xx); y=np.cross(z,xx)
    R=np.stack([xx,y,z]); return cv2.Rodrigues(R)[0].ravel(),-R@C
def luis_only(C):
    rv,tv=init_pose(np.array(C),(0,0,0.8))
    def r1(p):
        out=[(proj(np.array([(*LET[l],p[6]) for l in signs["L"]]),p[:3],p[3:6],FL0,0)-np.array(list(signs["L"].values()))).ravel()*3]
        i=7
        for k in ["far","left"]:
            v=walls["L"][k]; n=len(v); out.append((proj(wall_X(k,p[i:i+n]),p[:3],p[3:6],FL0,0)-v).ravel()); i+=n
        return np.concatenate(out)
    s0=np.r_[np.linspace(-9,9,len(walls["L"]["far"])),np.linspace(5,35,len(walls["L"]["left"]))]
    sol=least_squares(r1,np.r_[rv,tv,0.8,s0],loss="soft_l1",f_scale=3,max_nfev=3000); return sol
best=None
for C in [(41,6,1),(38,6,0.8),(42,8,1.2),(40,4,0.6),(44,6,1.5)]:
    sol=luis_only(C)
    if best is None or sol.cost<best.cost: best=sol
rvL,tvL=best.x[:3],best.x[3:6]; RL=cv2.Rodrigues(rvL)[0]
print("Luis init C",np.round(-RL.T@tvL,2),"h",round(best.x[6],2),"cost",round(best.cost,1))
h0=best.x[6]
def santi_only(f,C):
    rv,tv=init_pose(np.array(C),(0,0,0.8))
    def r1(p):
        out=[(proj(np.array([(*LET[l],h0) for l in signs["S"]]),p[:3],p[3:6],p[6],0)-np.array(list(signs["S"].values()))).ravel()*3]
        i=7
        for k in ["far","left"]:
            v=walls["S"][k]; n=len(v); out.append((proj(wall_X(k,p[i:i+n]),p[:3],p[3:6],p[6],0)-v).ravel()); i+=n
        return np.concatenate(out)
    s0=np.r_[np.linspace(-9,9,len(walls["S"]["far"])),np.linspace(5,35,len(walls["S"]["left"]))]
    return least_squares(r1,np.r_[rv,tv,f,s0],loss="soft_l1",f_scale=3,max_nfev=3000)
results=[]
for f in [650,750,850,1000,1200]:
    for C in [(41,-4,1),(39,-7,0.8),(42,0,1.2),(40,-8,1.0)]:
        sol=santi_only(f,C); results.append((sol.cost,f,C,sol))
results.sort(key=lambda r:r[0])
for c_,f,C,so in results[:6]:
    R=cv2.Rodrigues(so.x[:3])[0]; print("santi-only cost %.1f f=%.0f C=%s"%(c_,so.x[6],np.round(-R.T@so.x[3:6],2)))
cands=[]
for c_,f,C,so in results[:4]:
    rvS,tvS,fS0=so.x[:3],so.x[3:6],so.x[6]
    cL=(rvL,tvL,FL0,0.0); cS=(rvS,tvS,fS0,0.0)
    X=tri(cL,cS,uL,uS); bad=~np.isfinite(X).all(1)|(np.linalg.norm(X,axis=1)>300); X[bad]=[20,0,1]
    s0=[]
    for c,k,v in wl: s0+=list(np.linspace(-9,9,len(v)) if k=="far" else np.linspace(5,35,len(v)))
    x0=np.r_[FL0,0,rvL,tvL,fS0,0,rvS,tvS,h0,X.ravel(),s0]
    J=sparsity()
    sol=least_squares(res,x0,jac_sparsity=J,loss="huber",f_scale=2.0,x_scale="jac",max_nfev=300)
    cands.append((sol.cost,fS0,sol)); print("joint from fS0=%.0f cost %.0f -> fS %.1f"%(fS0,sol.cost,sol.x[8]),flush=True)
results=cands
cost,s,sol=min(results,key=lambda r:r[0]); x=sol.x
# second pass: drop outlier correspondences
fL,k1L,rvL,tvL,fS,k1S,rvS,tvS,h,X,ws=unpack(x)
eL=np.linalg.norm(proj(X,rvL,tvL,fL,k1L)-uL,axis=1); eS=np.linalg.norm(proj(X,rvS,tvS,fS,k1S)-uS,axis=1)
keep=np.maximum(eL,eS)<6
print("outliers removed",(~keep).sum(),"of",NP)
uL,uS,w=uL[keep],uS[keep],w[keep]; NP=len(uL); X=X[keep]
x0=np.r_[x[:NG],X.ravel(),ws]; J=sparsity()
sol=least_squares(res,x0,jac_sparsity=J,loss="huber",f_scale=2.0,x_scale="jac",max_nfev=500); x=sol.x
fL,k1L,rvL,tvL,fS,k1S,rvS,tvS,h,X,ws=unpack(x)
cam={"L":(rvL,tvL,fL,k1L),"S":(rvS,tvS,fS,k1S)}
eL=np.linalg.norm(proj(X,rvL,tvL,fL,k1L)-uL,axis=1); eS=np.linalg.norm(proj(X,rvS,tvS,fS,k1S)-uS,axis=1)
print(f"\nFINAL fL={fL:.1f} k1L={k1L:.4f} | fS={fS:.1f} k1S={k1S:.4f} | sign h={h:.2f} m")
print("correspondences: n=%d median %.2f px, p90 %.2f px"%(NP,np.median(np.r_[eL,eS]),np.percentile(np.r_[eL,eS],90)))
for c in "LS":
    Xl=np.array([(*LET[l],h) for l in signs[c]]); e=proj(Xl,*cam[c])-np.array(list(signs[c].values()))
    print(c,"letters px:",{l:np.round(v,1).tolist() for l,v in zip(signs[c],e)})
i=0
for c,k,v in wl:
    n=len(v); e=np.linalg.norm(proj(wall_X(k,ws[i:i+n]),*cam[c])-v,axis=1); i+=n
    print(f"  wall {c} {k}: n={n} median {np.median(e):.2f}px  span s=[{ws[i-n:i].min():.1f},{ws[i-n:i].max():.1f}]")
for c in "LS":
    R=cv2.Rodrigues(cam[c][0])[0]; print(c,"center",np.round(-R.T@cam[c][1],2))
# rider points height sanity
print("rider pts z percentiles (5,50,95):",np.round(np.percentile(X[len(ties['luis']):,2],[5,50,95]),2))
print("rider pts x range:",np.round(np.percentile(X[:,0],[2,98]),1),"y range:",np.round(np.percentile(X[:,1],[2,98]),1))
np.savez(S+"/joint.npz",x=x,NP=NP,uL=uL,uS=uS)
json.dump({"L":{"f":fL,"k1":k1L,"rv":rvL.tolist(),"tv":tvL.tolist()},"S":{"f":fS,"k1":k1S,"rv":rvS.tolist(),"tv":tvS.tolist()},"h_sign":h,
           "n_corr":int(NP),"corr_median_px":float(np.median(np.r_[eL,eS]))},open(S+"/joint.json","w"),indent=1)
