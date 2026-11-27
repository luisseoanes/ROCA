import cv2,numpy as np,json,sys
from scipy.optimize import least_squares
S=sys.argv[1]; F=S+"/frames"; C0=np.array([960.,540.]); FL0=713.0
exec(open(S+"/jointba.py").read().split("rel=np.load")[0].split('"""')[2])  # helpers: LET, signs, walls, clean
def proj(X,rv,tv,f,k1=0):
    Xc=np.atleast_2d(X)@cv2.Rodrigues(rv)[0].T+tv; x=Xc[:,:2]/Xc[:,2:3]; return x*f+C0
def wall_X(k,s):
    n=len(s); z=np.zeros(n); return {"far":np.c_[z,s,z],"left":np.c_[s,-10+z,z],"right":np.c_[s,10+z,z]}[k]
def init_pose(C,target):
    z=np.array(target,float)-C; z/=np.linalg.norm(z); xx=np.cross(z,[0,0,1]); xx/=np.linalg.norm(xx); y=np.cross(z,xx)
    R=np.stack([xx,y,z]); return cv2.Rodrigues(R)[0].ravel(),-R@C
def r1(p):
    out=[(proj(np.array([(*LET[l],p[6]) for l in signs["L"]]),p[:3],p[3:6],FL0)-np.array(list(signs["L"].values()))).ravel()*3]
    i=7
    for k in ["far","left"]:
        v=walls["L"][k]; n=len(v); out.append((proj(wall_X(k,p[i:i+n]),p[:3],p[3:6],FL0)-v).ravel()); i+=n
    return np.concatenate(out)
best=None
for C in [(41,6,1),(38,6,0.8),(42,8,1.2),(40,4,0.6),(44,6,1.5)]:
    rv,tv=init_pose(np.array(C),(0,0,0.8))
    s0=np.r_[np.linspace(-9,9,len(walls["L"]["far"])),np.linspace(5,35,len(walls["L"]["left"]))]
    sol=least_squares(r1,np.r_[rv,tv,0.8,s0],loss="soft_l1",f_scale=3,max_nfev=3000)
    if best is None or sol.cost<best.cost: best=sol
rv,tv,h=best.x[:3],best.x[3:6],best.x[6]; R=cv2.Rodrigues(rv)[0]; C=-R.T@tv
print("Luis C",np.round(C,2),"h",round(h,2))
def ground(u):
    d=R.T@np.r_[(np.array(u)-C0)/FL0,1]; s=-C[2]/d[2]; return C+s*d
P=json.load(open(S+"/poles.json"))
for k,u in P["L"].items(): print(k,np.round(ground(u)[:2],2))
json.dump({"rv":rv.tolist(),"tv":tv.tolist(),"f":FL0,"h":h},open(S+"/luiscal.json","w"))
