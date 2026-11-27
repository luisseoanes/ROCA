import cv2,numpy as np,json,sys
from scipy.optimize import least_squares
S=sys.argv[1]; F=S+"/frames"; C0=np.array([960.,540.])
exec(open(S+"/jointba.py").read().split("rel=np.load")[0].split('"""')[2])
def proj(X,rv,tv,f):
    Xc=np.atleast_2d(X)@cv2.Rodrigues(rv)[0].T+tv; return Xc[:,:2]/Xc[:,2:3]*f+C0
def wall_X(k,s):
    n=len(s); z=np.zeros(n); return {"far":np.c_[z,s,z],"left":np.c_[s,-10+z,z]}[k]
def init_pose(C,target):
    z=np.array(target,float)-C; z/=np.linalg.norm(z); xx=np.cross(z,[0,0,1]); xx/=np.linalg.norm(xx); y=np.cross(z,xx)
    R=np.stack([xx,y,z]); return cv2.Rodrigues(R)[0].ravel(),-R@C
f=875; best=None
for C in [(38,-0.4,1.2),(40,-3,1),(37,1,1.3),(42,-1,1.5)]:
    rv,tv=init_pose(np.array(C),(0,0,1))
    def r1(p):
        out=[(proj(np.array([(*LET[l],1.1) for l in signs["S"]]),p[:3],p[3:6],f)-np.array(list(signs["S"].values()))).ravel()*3]
        i=6
        for k in ["far","left"]:
            v=walls["S"][k]; n=len(v); out.append((proj(wall_X(k,p[i:i+n]),p[:3],p[3:6],f)-v).ravel()); i+=n
        return np.concatenate(out)
    s0=np.r_[np.linspace(-9,9,len(walls["S"]["far"])),np.linspace(5,35,len(walls["S"]["left"]))]
    sol=least_squares(r1,np.r_[rv,tv,s0],loss="soft_l1",f_scale=3,max_nfev=3000)
    if best is None or sol.cost<best.cost: best=sol
p=best.x; R=cv2.Rodrigues(p[:3])[0]; r=best.fun
print("Samsung solo f=875: C=%s letras(px)=%s paredes mediana %.2f px"%(np.round(-R.T@p[3:6],2),np.round(r[:4]/3,1),np.median(np.abs(r[4:]))))
print("  ángulos (deg):",np.round(cv2.RQDecomp3x3(R)[0],2))
c=json.load(open(S+"/final_pp.json")); R2=cv2.Rodrigues(np.array(c["S"]["rv"]))[0]; print("  conjunto      :",np.round(cv2.RQDecomp3x3(R2)[0],2))
json.dump({"rv":p[:3].tolist(),"tv":p[3:6].tolist(),"f":f},open(S+"/santi_alone.json","w"))
lc=json.load(open(S+"/luiscal.json"))
def Pm(rv,tv,f): return np.array([[f,0,960],[0,f,540],[0,0,1]])@np.hstack([cv2.Rodrigues(np.array(rv))[0],np.array(tv)[:,None]])
PL=Pm(lc["rv"],lc["tv"],lc["f"]); PS=Pm(p[:3],p[3:6],f)
ties=json.load(open(F+"/ties.json")); d=np.load(S+"/u/pairs.npz"); P=json.load(open(S+"/poles.json"))
match=[('L1r','S5r'),('L3w','S13w'),('L4w','S2w'),('L5w','S3w'),('L6r','S7r'),('L10w','S9w'),('L2w','S1w'),('L7r','S6r'),('L9r','S8r'),('L11r','S11r'),('L12w','S12w')]
sets={"far(logos,A)":([[744,635],[855,624],[967,625]],[[889,671],[1013,662],[1139,670]]),"SIFT":(ties["luis"],ties["santi"]),
      "palos":([P["L"][a] for a,b in match],[P["S"][b] for a,b in match]),"jinete":(d["L"],d["S"])}
def reproj(X,Pm_):
    x=(Pm_@np.c_[X,np.ones(len(X))].T).T; return x[:,:2]/x[:,2:]
for n,(a,b) in sets.items():
    a=np.array(a,float); b=np.array(b,float)
    X=cv2.triangulatePoints(PL,PS,a.T,b.T); X=(X[:3]/X[3]).T
    e=np.maximum(np.linalg.norm(reproj(X,PL)-a,axis=1),np.linalg.norm(reproj(X,PS)-b,axis=1))
    msg=f"{n}: n={len(a)} error mediano {np.median(e):.2f} px"
    if n in("far(logos,A)","palos"): msg+="  3D: "+str(np.round(X,1).tolist())
    if n=="jinete": msg+=f"  altura p5/p50/p95 {np.round(np.percentile(X[:,2],[5,50,95]),2)}"
    print(msg)
