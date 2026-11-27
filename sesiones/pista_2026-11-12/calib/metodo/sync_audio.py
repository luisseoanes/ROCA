import numpy as np, sys
from scipy.signal import fftconvolve, butter, sosfiltfilt
S=sys.argv[1]; sr=16000
a=np.fromfile(f"{S}/luis.pcm",np.int16).astype(np.float32)/32768
b=np.fromfile(f"{S}/santi.pcm",np.int16).astype(np.float32)/32768
print("dur luis %.2f santi %.2f"%(len(a)/sr,len(b)/sr))
sos=butter(4,[200,4000],btype='band',fs=sr,output='sos')
a=sosfiltfilt(sos,a); b=sosfiltfilt(sos,b)
def xcorr(x,y):  # lag such that x[t+lag] ~ y[t]
    c=fftconvolve(x,y[::-1],mode='full'); lags=np.arange(-len(y)+1,len(x)); return lags,c
# coarse: envelope at 100 Hz
def env(x,h=160):
    n=len(x)//h; e=np.abs(x[:n*h]).reshape(n,h).mean(1); e=np.log(e+1e-5); return e-e.mean()
ea,eb=env(a),env(b)
lags,c=xcorr(ea,eb); i=np.argmax(c); print("coarse lag (s, santi t=0 -> luis t):",lags[i]/100, "peak/std",c[i]/c.std())
coarse=lags[i]/100
# fine, windowed across overlap: for santi times T, find luis time
res=[]
for T in np.arange(10, len(b)/sr-20, 20):
    w=int(4*sr); s0=int(T*sr); y=b[s0:s0+w]
    c0=int((T+coarse)*sr); m=int(0.5*sr)
    x=a[max(0,c0-m):c0+w+m]
    if len(x)<w+2*m: continue
    cc=fftconvolve(x,y[::-1],mode='valid'); k=np.argmax(np.abs(cc))
    # parabolic subsample
    if 0<k<len(cc)-1:
        y0,y1,y2=np.abs(cc[k-1:k+2]); d=0.5*(y0-y2)/(y0-2*y1+y2)
    else: d=0
    lag=(c0-m+k+d)/sr - T
    q=np.abs(cc[k])/ (np.median(np.abs(cc))+1e-9)
    res.append((T,lag,q)); print("santi %6.1f s  -> offset %.5f s  quality %.1f"%(T,lag,q))
r=np.array(res); good=r[r[:,2]>8]
p=np.polyfit(good[:,0],good[:,1],1); print("fit: offset = %.6f + %.3e * t_santi  (n=%d)"%(p[1],p[0],len(good)))
print("resid ms", np.round((good[:,1]-np.polyval(p,good[:,0]))*1000,2))
np.save(f"{S}/audio_sync.npy",r)
