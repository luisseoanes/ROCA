import cv2,numpy as np,json,sys
WR=float(sys.argv[2]); TAG=sys.argv[3]
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
S=sys.argv[1]; F=S+"/frames"; C0=np.array([960.,540.]); FL0=713.0
exec(open(S+"/jointba.py").read().split("rel=np.load")[0].split('"""')[2])   # LET, signs, walls(clean)
P=json.load(open(S+"/poles.json"))
match=[('L1r','S5r'),('L3w','S13w'),('L4w','S2w'),('L5w','S3w'),('L6r','S7r'),('L10w','S9w'),('L2w','S1w'),('L7r','S6r'),('L9r','S8r'),('L11r','S11r'),('L12w','S12w')]
gL=np.array([P["L"][a] for a,b in match],float); gS=np.array([P["S"][b] for a,b in match],float); NG_=len(match)
ties=json.load(open(F+"/ties.json")); d=np.load(S+"/u/pairs.npz")
uL=np.vstack([ties["luis"],d["L"]]).astype(float); uS=np.vstack([ties["santi"],d["S"]]).astype(float)
w=np.r_[np.full(len(ties["luis"]),1.0),np.full(len(d["L"]),WR)]; NP=len(uL)
wl=[(c,k,walls[c][k]) for c in "LS" for k in ["far","left"]]; NW=sum(len(v) for *_,v in wl)
def proj(X,rv,tv,f,k1,cx=960.,cy=540.):
    Xc=X@cv2.Rodrigues(rv)[0].T+tv; x=Xc[:,:2]/Xc[:,2:3]; r2=(x**2).sum(1,keepdims=True); return x*(1+k1*r2)*f+np.array([cx,cy])
def undist(u,f,k1):
    x=(u-C0)/f
    for _ in range(10): r2=(x**2).sum(1,keepdims=True); x=((u-C0)/f)/(1+k1*r2)
    return x
def wall_X(k,s):
    n=len(s); z=np.zeros(n); return {"far":np.c_[z,s,z],"left":np.c_[s,-10+z,z]}[k]
NC=21  # fL k1L rvL tvL | fS k1S rvS tvS | h
o_g=NC; o_X=o_g+2*NG_; o_w=o_X+3*NP
PP=[0,0,0,0]
def unpack(x):
    PP[:]=x[17:21]
    return x[0],x[1],x[2:5],x[5:8],x[8],x[9],x[10:13],x[13:16],x[16],x[o_g:o_X].reshape(-1,2),x[o_X:o_w].reshape(-1,3),x[o_w:]
def res(x):
    fL,k1L,rvL,tvL,fS,k1S,rvS,tvS,h,G,X,ws=unpack(x); cam={"L":(rvL,tvL,fL,k1L,960+PP[0],540+PP[1]),"S":(rvS,tvS,fS,k1S,960+PP[2],540+PP[3])}; r=[]
    G3=np.c_[G,np.zeros(len(G))]
    r+= [((proj(G3,*cam["L"])-gL)*2).ravel(), ((proj(G3,*cam["S"])-gS)*2).ravel()]
    sw=np.sqrt(w)[:,None]; r+=[((proj(X,*cam["L"])-uL)*sw).ravel(),((proj(X,*cam["S"])-uS)*sw).ravel()]
    for c in "LS":
        Xl=np.array([(*LET[l],h) for l in signs[c]]); r.append((proj(Xl,*cam[c])-np.array(list(signs[c].values()))).ravel()*3)
    i=0
    for c,k,v in wl: n=len(v); r.append((proj(wall_X(k,ws[i:i+n]),*cam[c])-v).ravel()); i+=n
    r.append([(fL-FL0)/FL0*300,k1L*50,k1S*50,(h-1.0)*1,*(np.array(PP)/40.0)])
    return np.concatenate(r)
def sparsity(m,n):
    J=lil_matrix((m,n),dtype=int); row=0; cL=list(range(0,8)); cS=list(range(8,16))
    for cc in (cL,cS):
        for i in range(NG_):
            for _ in range(2): J[row,cc+[o_g+2*i,o_g+2*i+1]]=1; row+=1
    for cc in (cL,cS):
        for i in range(NP):
            for _ in range(2): J[row,cc+list(range(o_X+3*i,o_X+3*i+3))]=1; row+=1
    for c in "LS":
        for _ in range(2*len(signs[c])): J[row,(cL if c=="L" else cS)+[16]]=1; row+=1
    i=0
    for c,k,v in wl:
        for j in range(len(v)):
            for _ in range(2): J[row,(cL if c=="L" else cS)+[o_w+i+j]]=1; row+=1
        i+=len(v)
    for j,col in enumerate([0,1,9,16]): J[row+j,col]=1
    for j in range(4): J[row+4+j,17+j]=1
    J[:row,17:21]=1
    return J
# init
lc=json.load(open(S+"/luiscal.json")); rvL=np.array(lc["rv"]); tvL=np.array(lc["tv"]); h0=lc["h"]
RL=cv2.Rodrigues(rvL)[0]; CL=-RL.T@tvL
def ground(u):
    dd=RL.T@np.r_[(np.array(u)-C0)/FL0,1]; s=-CL[2]/dd[2]; return (CL+s*dd)[:2]
o=np.array([[*ground(a),0] for a in gL]+[[20,-10,h0]]); im=np.vstack([gS,[[593,662]]])
sa=json.load(open(S+"/santi_alone.json")); best=(0,sa["f"],np.array(sa["rv"]),np.array(sa["tv"]))
_,fS0,rvS,tvS=best; print("init Samsung f",fS0)
PL_=np.hstack([RL,tvL[:,None]]); PS_=np.hstack([cv2.Rodrigues(rvS)[0],tvS[:,None]])
X=cv2.triangulatePoints(PL_,PS_,undist(uL,FL0,0).T,undist(uS,fS0,0).T); X=(X[:3]/X[3]).T
bad=~np.isfinite(X).all(1)|(np.abs(X).max(1)>200); X[bad]=[20,0,1.5]
G0=np.array([ground(a) for a in gL]); ws0=[]
for c,k,v in wl: ws0+=list(np.linspace(-9,9,len(v)) if k=="far" else np.linspace(5,35,len(v)))
x0=np.r_[FL0,0,rvL,tvL,fS0,0,rvS,tvS,h0,0,0,0,0,G0.ravel(),X.ravel(),ws0]
for rnd in range(2):
    J=sparsity(len(res(x0)),len(x0))
    sol=least_squares(res,x0,jac_sparsity=J,loss="huber",f_scale=2.0,x_scale="jac",max_nfev=400)
    fL,k1L,rvL,tvL,fS,k1S,rvS,tvS,h,G,X,ws=unpack(sol.x); cam={"L":(rvL,tvL,fL,k1L,960+PP[0],540+PP[1]),"S":(rvS,tvS,fS,k1S,960+PP[2],540+PP[3])}
    eL=np.linalg.norm(proj(X,*cam["L"])-uL,axis=1); eS=np.linalg.norm(proj(X,*cam["S"])-uS,axis=1); e=np.maximum(eL,eS)
    keep=e<max(8,3*np.median(e)); print(f"round {rnd}: fS={fS:.1f} fL={fL:.1f} drop {(~keep).sum()}/{NP}",flush=True)
    if rnd==0:
        uL,uS,w,X=uL[keep],uS[keep],w[keep],X[keep]; NP=len(uL); o_w=o_X+3*NP
        x0=np.r_[sol.x[:o_X],X.ravel(),ws]
x=sol.x
fL,k1L,rvL,tvL,fS,k1S,rvS,tvS,h,G,X,ws=unpack(x); cam={"L":(rvL,tvL,fL,k1L,960+PP[0],540+PP[1]),"S":(rvS,tvS,fS,k1S,960+PP[2],540+PP[3])}
print("centros opticos (dx,dy) iPhone",np.round(PP[:2],1),"Samsung",np.round(PP[2:],1))
print(f"\nFINAL  iPhone f={fL:.1f} k1={k1L:.4f} | Samsung f={fS:.1f} k1={k1S:.4f} | altura placas {h:.2f} m")
G3=np.c_[G,np.zeros(len(G))]
for c,g in [("L",gL),("S",gS)]: print(c,"palos px:",np.round(np.linalg.norm(proj(G3,*cam[c])-g,axis=1),1))
eL=np.linalg.norm(proj(X,*cam["L"])-uL,axis=1); eS=np.linalg.norm(proj(X,*cam["S"])-uS,axis=1)
print("correspondencias n=%d mediana %.2f px p90 %.2f px"%(NP,np.median(np.r_[eL,eS]),np.percentile(np.r_[eL,eS],90)))
for c in "LS":
    Xl=np.array([(*LET[l],h) for l in signs[c]]); print(c,"letras px:",{l:np.round(v,1).tolist() for l,v in zip(signs[c],proj(Xl,*cam[c])-np.array(list(signs[c].values())))})
i=0
for c,k,v in wl:
    n=len(v); e=np.linalg.norm(proj(wall_X(k,ws[i:i+n]),*cam[c])-v,axis=1); i+=n; print(f"  pared {c} {k}: mediana {np.median(e):.2f}px")
for c in "LS":
    R=cv2.Rodrigues(cam[c][0])[0]; print(c,"centro",np.round(-R.T@cam[c][1],2))
print("palos en pista (x,y):",np.round(G,1).tolist())
zr=X[len(ties['luis']):,2] if len(X)>len(ties['luis']) else X[:,2]
print("altura puntos del jinete p5/p50/p95:",np.round(np.percentile(zr,[5,50,95]),2))
np.savez(S+f"/final_{TAG}.npz",x=x,o_X=o_X,o_w=o_w,NP=NP)
json.dump({"pp":list(map(float,PP)),"L":{"f":fL,"k1":k1L,"rv":rvL.tolist(),"tv":tvL.tolist()},"S":{"f":fS,"k1":k1S,"rv":rvS.tolist(),"tv":tvS.tolist()},"h_sign":h,"poles":G.tolist(),
  "corr_median_px":float(np.median(np.r_[eL,eS])),"n_corr":int(NP)},open(S+f"/final_{TAG}.json","w"),indent=1)

PLm=np.array([[fL,0,960+PP[0]],[0,fL,540+PP[1]],[0,0,1]])@np.hstack([cv2.Rodrigues(rvL)[0],tvL[:,None]])
PSm=np.array([[fS,0,960+PP[2]],[0,fS,540+PP[3]],[0,0,1]])@np.hstack([cv2.Rodrigues(rvS)[0],tvS[:,None]])
Xf=cv2.triangulatePoints(PLm,PSm,np.array([[744,635],[855,624],[967,625]],float).T,np.array([[889,671],[1013,662],[1139,670]],float).T)
print("fondo triangulado (logo1,A,logo2):",np.round((Xf[:3]/Xf[3]).T,2).tolist())
