import cv2,numpy as np,sys,json
F=sys.argv[1]
A=cv2.imread(F+"/luis_bg.png",0); B=cv2.imread(F+"/santi_bg.png",0)
clahe=cv2.createCLAHE(3.0,(8,8)); A2,B2=clahe.apply(A),clahe.apply(B)
sift=cv2.SIFT_create(nfeatures=20000,contrastThreshold=0.02)
ka,da=sift.detectAndCompute(A2,None); kb,db=sift.detectAndCompute(B2,None)
m=cv2.BFMatcher().knnMatch(da,db,k=2)
good=[x for x,y in m if x.distance<0.75*y.distance]
pa=np.float32([ka[g.queryIdx].pt for g in good]); pb=np.float32([kb[g.trainIdx].pt for g in good])
# mutual check
m2=cv2.BFMatcher().knnMatch(db,da,k=1); back={x[0].queryIdx:x[0].trainIdx for x in m2}
mut=np.array([back.get(g.trainIdx)==g.queryIdx for g in good])
pa,pb=pa[mut],pb[mut]
Fm,inl=cv2.findFundamentalMat(pa,pb,cv2.FM_RANSAC,2.0,0.999,20000)
inl=inl.ravel().astype(bool); pa,pb=pa[inl],pb[inl]
print("matches",len(good),"mutual",mut.sum(),"F inliers",len(pa))
# keep spatially spread: grid 40px on A
key=(pa//40).astype(int); _,idx=np.unique(key[:,0]*1000+key[:,1],return_index=True)
pa,pb=pa[idx],pb[idx]; print("after grid",len(pa))
json.dump({"luis":pa.tolist(),"santi":pb.tolist()},open(F+"/ties.json","w"))
va=cv2.cvtColor(A,cv2.COLOR_GRAY2BGR); vb=cv2.cvtColor(B,cv2.COLOR_GRAY2BGR)
rng=np.random.default_rng(0)
for p,q in zip(pa,pb):
    c=tuple(int(x) for x in rng.integers(60,255,3))
    cv2.circle(va,tuple(int(v) for v in p),5,c,-1); cv2.circle(vb,tuple(int(v) for v in q),5,c,-1)
cv2.imwrite(F+"/ties.jpg",cv2.resize(np.hstack([va,vb]),None,fx=0.5,fy=0.5))
