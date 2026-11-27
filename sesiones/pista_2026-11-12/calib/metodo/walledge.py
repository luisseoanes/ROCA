import cv2,numpy as np,json,sys
F=sys.argv[1]
def trace(im, x0,x1, yfun, win, step=10):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).astype(np.float32),(5,5),1.5)
    gy=np.zeros_like(g); gy[1:-1]=g[:-2]-g[2:]   # positive where bright above, dark below
    pts=[]
    for x in range(x0,x1,step):
        yc=int(yfun(x)); ys=np.arange(yc-win,yc+win)
        col=gy[ys, x-2:x+3].mean(1); k=int(np.argmax(col))
        if col[k]>6: pts.append([x, float(ys[k])])
    return pts
L=cv2.imread(F+"/luis_bg.png"); Sa=cv2.imread(F+"/santi_bg.png")
lines={
 "luis":{"far":trace(L,650,1085,lambda x:652,10),
         "left":trace(L,20,630,lambda x:735+(655-735)*(x-0)/640,22),
         "right":trace(L,1110,1900,lambda x:640+(800-640)*(x-1110)/790,40)},
 "santi":{"far":trace(Sa,780,1290,lambda x:688,10),
          "left":trace(Sa,20,760,lambda x:815+(688-815)*(x-0)/770,25),
          "right":trace(Sa,1330,1900,lambda x:695+(760-695)*(x-1330)/570,30)}}
json.dump(lines,open(F+"/wall_lines_raw.json","w"))
for n,im in [("luis",L),("santi",Sa)]:
    v=im.copy()
    for k,c in zip(["far","left","right"],[(0,0,255),(0,255,0),(255,0,0)]):
        for x,y in lines[n][k]: cv2.circle(v,(int(x),int(round(y))),3,c,-1)
    cv2.imwrite(F+f"/{n}_walls.png",v)
    print(n,{k:len(v_) for k,v_ in lines[n].items()})
