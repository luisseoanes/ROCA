import cv2,numpy as np,json,sys
S=sys.argv[1]; c=json.load(open(S+"/"+sys.argv[2])); F=S+"/frames"
pp=c.get("pp",[0,0,0,0])
LET={"A":(0,0),"K":(6,10),"E":(20,10),"H":(34,10),"C":(40,0),"M":(34,-10),"B":(20,-10),"F":(6,-10),"D":(6,0),"X":(20,0),"G":(34,0)}
h=c["h_sign"]
for k,img,(dx,dy) in [("L","luis_bg.png",pp[:2]),("S","santi_bg.png",pp[2:])]:
    im=cv2.imread(F+"/"+img); K=np.array([[c[k]["f"],0,960+dx],[0,c[k]["f"],540+dy],[0,0,1]]); D=np.array([c[k]["k1"],0,0,0,0])
    rv=np.array(c[k]["rv"]); tv=np.array(c[k]["tv"]); R=cv2.Rodrigues(rv)[0]
    def P(X):
        X=np.atleast_2d(np.asarray(X,float)); z=(X@R.T+tv)[:,2]
        uv=cv2.projectPoints(X,rv,tv,K,D)[0].reshape(-1,2); uv[z<0.3]=np.nan; return uv
    def line(a,b,col,th=2):
        t=np.linspace(0,1,200)[:,None]; uv=P(np.array(a)*(1-t)+np.array(b)*t)
        for p,q in zip(uv[:-1],uv[1:]):
            if np.isfinite(p).all() and np.isfinite(q).all() and np.abs(p).max()<5000 and np.abs(q).max()<5000: cv2.line(im,tuple(p.astype(int)),tuple(q.astype(int)),col,th)
    for x0 in range(0,41,10): line((x0,-10,0),(x0,10,0),(0,200,255),1)
    for y0 in [-5,0,5]: line((0,y0,0),(40,y0,0),(0,200,255),1)
    line((0,-10,0),(40,-10,0),(0,255,0)); line((0,10,0),(40,10,0),(0,255,0)); line((0,-10,0),(0,10,0),(0,255,0))
    for n,(x,y) in LET.items():
        u=P([x,y,h])[0]
        if np.isfinite(u).all() and 0<=u[0]<1920 and 0<=u[1]<1080:
            cv2.circle(im,tuple(u.astype(int)),6,(255,0,255),2); cv2.putText(im,n,(int(u[0])+6,int(u[1])-8),0,0.9,(255,0,255),2)
    for g in c["poles"]:
        u=P([g[0],g[1],0])[0]
        if np.isfinite(u).all(): cv2.drawMarker(im,tuple(u.astype(int)),(0,0,255),cv2.MARKER_CROSS,14,2)
    cv2.imwrite(F+f"/overlay_{k}.jpg",im)
