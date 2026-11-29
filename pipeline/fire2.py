import numpy as np, scipy.signal as ss, wave, sys
SR=44100; L=int(sys.argv[1]) if len(sys.argv)>1 else 600
N=SR*L; rng=np.random.default_rng(7); t=np.arange(N)/SR
def lp(x,f,o=2): b,a=ss.butter(o,f/(SR/2)); return ss.lfilter(b,a,x)
def hp(x,f,o=2): b,a=ss.butter(o,f/(SR/2),'high'); return ss.lfilter(b,a,x)
def bp(x,lo,hi,o=2): b,a=ss.butter(o,[lo/(SR/2),hi/(SR/2)],'band'); return ss.lfilter(b,a,x)
def slow(rate,n=N):  # smooth random 0..1 modulation
    k=max(2,int(L*rate)); v=rng.random(k+3); x=np.interp(np.linspace(0,k,n),np.arange(k+3),v); return lp(x,rate*2+0.01,1)
def norm(x): return x/np.max(np.abs(x))
# fire intensity envelope (breathing of the fire)
inten=0.55+0.45*norm(slow(0.08)-slow(0.08).min())
# 1. low roar / flame lapping: brown noise, slow gusts
br=np.cumsum(rng.standard_normal(N)); br=hp(br,25); roar=bp(br,40,320)*(0.5+0.5*slow(1.2))*inten
# 2. hiss: venting gas, high band, slow random swells
hiss=bp(rng.standard_normal(N),2500,9000)*(0.15+0.85*slow(0.6)**2)*inten
# 3. crackles: clustered Poisson, log-normal amplitudes, varied spectra
L_out=np.zeros((N,2))
def place(sig,pos,pan):
    e=min(N,pos+len(sig)); s=sig[:e-pos]
    L_out[pos:e,0]+=s*np.cos(pan*np.pi/2); L_out[pos:e,1]+=s*np.sin(pan*np.pi/2)
nb=int(L*0.9)  # bursts
bt=np.sort(rng.uniform(0,L-1,nb))
for b in bt:
    k=rng.poisson(4)+1; pan=np.clip(rng.normal(0.5,0.15),0,1)
    times=b+np.cumsum(rng.exponential(0.045,k))
    for tt in times:
        if tt>=L-0.1: continue
        n=int(SR*rng.uniform(0.0006,0.004)); a=np.exp(rng.normal(-1.6,0.7))*np.interp(tt,t[::SR],inten[::SR])
        c=rng.standard_normal(n)*np.exp(-np.arange(n)/(n/4))
        lo=rng.uniform(800,3500); c=bp(np.pad(c,(0,200)),lo,min(lo*rng.uniform(2,4),15000))
        place(c*a,int(tt*SR),np.clip(pan+rng.normal(0,0.05),0,1))
# sparse single ticks everywhere
for tt in rng.uniform(0,L-0.1,int(L*6)):
    n=int(SR*0.0008); c=rng.standard_normal(n)*np.exp(-np.arange(n)/(n/3))
    place(bp(np.pad(c,(0,100)),2000,10000)*np.exp(rng.normal(-2.6,0.5)),int(tt*SR),rng.uniform(0.3,0.7))
# 4. pops: occasional resonant snaps (soft, no startles)
for tt in rng.uniform(1,L-1,int(L*0.12)):
    n=int(SR*0.12); tt_=np.arange(n)/SR; f=rng.uniform(600,1800)
    s=np.sin(2*np.pi*f*tt_)*np.exp(-tt_*rng.uniform(40,90))*0.5+rng.standard_normal(n)*np.exp(-tt_*300)
    s+=0.6*np.sin(2*np.pi*rng.uniform(70,120)*tt_)*np.exp(-tt_*35)
    place(s*np.exp(rng.normal(-1.2,0.3)),int(tt*SR),rng.uniform(0.35,0.65))
# 5. log settling: rare soft thud + rustle
for tt in rng.uniform(5,L-5,int(L/90)):
    n=int(SR*0.9); tt_=np.arange(n)/SR
    s=lp(rng.standard_normal(n),400)*np.exp(-tt_*5)*0.8+bp(rng.standard_normal(n),1500,6000)*np.exp(-tt_*3)*0.15
    place(s*0.35,int(tt*SR),0.5)
cr=L_out
# outdoor feel: tiny early reflections
for d,g in [(0.011,0.18),(0.023,0.1),(0.041,0.06)]:
    k=int(d*SR); cr[k:]+=cr[:-k][:, ::-1]*g
roar=norm(roar); hiss=norm(hiss)
fire=np.zeros((N,2))
fire+=0.55*np.stack([roar,np.roll(roar,int(0.004*SR))],1)
fire+=0.10*np.stack([hiss,np.roll(hiss,int(0.007*SR))],1)
fire+=0.9*cr/np.percentile(np.abs(cr),99.97)
# soft limiter so nothing startles
fire=np.tanh(fire*1.2)/np.tanh(1.2)
# loop crossfade
f=SR*3; w=np.linspace(0,1,f)[:,None]; fire[:f]=fire[:f]*w+fire[-f:]*(1-w); fire=fire[:-f]
np.save('fire_layer.npy',fire.astype(np.float32))
print(fire.shape, np.abs(fire).max())
