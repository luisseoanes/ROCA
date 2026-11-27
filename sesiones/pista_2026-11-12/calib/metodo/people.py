import cv2,numpy as np,sys
from rtmlib import Body
vid,out,step=sys.argv[1],sys.argv[2],int(sys.argv[3])
m=Body(mode="balanced",backend="onnxruntime",device="cpu")
cap=cv2.VideoCapture(vid); i=0; res={}
while True:
    ok,f=cap.read()
    if not ok: break
    if i%step==0:
        kp,sc=m(f)
        res[i]=(np.asarray(kp,np.float32),np.asarray(sc,np.float32))
        if i%1000==0: print(vid,i,flush=True)
    i+=1
np.save(out,res,allow_pickle=True)
print("done",vid,len(res))
