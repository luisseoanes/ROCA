import numpy as np,sys
S=sys.argv[1]; OFF=64.684
tL=np.sort(np.loadtxt(S+"/ts/luis.txt",comments="#"))/1000; tS=np.sort(np.loadtxt(S+"/ts/santi.txt",comments="#"))/1000
def src(ts,T):  # nearest source frame time
    i=np.clip(np.searchsorted(ts,T),1,len(ts)-1); j=np.where(np.abs(ts[i-1]-T)<np.abs(ts[i]-T),i-1,i); return ts[j]
PL=np.load(S+"/u/people_IPHONE.npy",allow_pickle=True).item(); PS=np.load(S+"/u/people_SAMSUNG.npy",allow_pickle=True).item()
L,Sx,fr,dts=[],[],[],[]
for n in sorted(set(PL)&set(PS)):
    T=n/30
    if T<8 or T>428: continue
    kl,sl=PL[n]; ks,ss=PS[n]
    gl=[i for i in range(len(kl)) if sl[i].mean()>0.45]; gs=[i for i in range(len(ks)) if ss[i].mean()>0.45]
    if len(gl)!=1 or len(gs)!=1: continue
    dt=(src(tL,T+OFF)-OFF)-src(tS,T)
    if abs(dt)>0.017: continue
    a,b=kl[gl[0]],ks[gs[0]]; m=(sl[gl[0]]>0.6)&(ss[gs[0]]>0.6)
    L.append(a[m]); Sx.append(b[m]); fr+= [n]*m.sum(); dts.append(dt)
L=np.vstack(L); Sx=np.vstack(Sx)
print("pairs frames",len(dts),"points",len(L),"mean |dt| ms",np.mean(np.abs(dts))*1000)
np.savez(S+"/u/pairs.npz",L=L,S=Sx,frame=np.array(fr))
