import numpy as np, scipy.signal as ss, wave, sys
SR=44100; L=600; N=SR*L; t=np.arange(N)/SR
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 5)
def filt(x,lo=None,hi=None,o=2):
    if lo and hi: b,a=ss.butter(o,[lo/(SR/2),hi/(SR/2)],'band')
    elif hi: b,a=ss.butter(o,hi/(SR/2))
    else: b,a=ss.butter(o,lo/(SR/2),'high')
    return ss.lfilter(b,a,x,axis=0)
def noise(): return rng.standard_normal((N,2)).astype(np.float32)
def slow(rate,lo=0.0,hi=1.0):
    k=max(3,int(L*rate)); v=rng.random(k+1); v[-1]=v[0]
    return lo+(hi-lo)*np.interp(np.linspace(0,k,N),np.arange(k+1),v)
def norm(x): return x/(np.abs(x).max()+1e-9)
def loopify(m):
    f=SR*4; w=np.linspace(0,1,f)[:,None]; m=m.copy(); m[:f]=m[:f]*w+m[-f:]*(1-w); return m[:-f]
def save(name,m,g=0.6):
    m=np.tanh(m*1.2); m=m/np.abs(m).max()*g
    with wave.open(name,'wb') as w_: w_.setnchannels(2); w_.setsampwidth(2); w_.setframerate(SR); w_.writeframes((m*32767).astype('<i2').tobytes())
def waves(spacing=(8,10.5)):
    env=np.zeros(N); wash=np.zeros(N); tt=1.0
    while tt<L:
        rise=rng.uniform(2.2,3.2); dec=rng.uniform(4.5,6.5); a=rng.uniform(0.6,1.0)
        n=int((rise+dec)*SR); x=np.arange(n)/SR
        e=np.where(x<rise,np.sin(np.pi/2*x/rise)**2,np.exp(-(x-rise)*0.9))*a
        wsh=np.where(x<rise,0,(1-np.exp(-(x-rise)*3))*np.exp(-(x-rise)*0.55))*a
        i=int(tt*SR); j=min(N,i+n); env[i:j]+=e[:j-i]; wash[i:j]+=wsh[:j-i]
        tt+=rng.uniform(*spacing)
    pan=slow(0.02,0.35,0.65)
    lo=filt(noise(),hi=350); mid=filt(noise(),300,1800); hi=filt(noise(),3000,9000)
    body=norm(lo)*(0.25+env[:,None])+norm(mid)*env[:,None]**1.6*0.8
    body[:,0]*=pan*2; body[:,1]*=(1-pan)*2
    return norm(body), norm(hi*wash[:,None])
def breeze(): return norm(filt(noise(),200,900))*slow(0.05,0.2,1.0)[:,None]
def creak():
    out=np.zeros((N,2))
    for tt in rng.uniform(5,L-5,int(L/45)):
        n=int(SR*0.6); x=np.arange(n)/SR; f=rng.uniform(140,220)*(1+0.15*x)
        s=ss.sawtooth(2*np.pi*np.cumsum(f)/SR)*np.sin(np.pi*x/0.6)**2*(0.5+0.5*np.sin(2*np.pi*23*x))
        s=filt(s,400,2200); i=int(tt*SR); out[i:i+n,0]+=s*0.6; out[i:i+n,1]+=s*0.4
    return norm(out)
def leaves(dens=160):
    out=np.zeros((N,2)); idx=rng.integers(0,N-200,int(L*dens)); amp=np.exp(rng.normal(-1.5,0.7,len(idx)))
    pn=rng.random(len(idx))
    np.add.at(out[:,0],idx,amp*np.cos(pn*np.pi/2)); np.add.at(out[:,1],idx,amp*np.sin(pn*np.pi/2))
    k=np.exp(-np.arange(int(SR*0.006))/(SR*0.0012)); out=ss.lfilter(k,[1],out,axis=0)
    out=filt(out,1500,7000)
    bed=filt(noise(),hi=5000)*0.5+filt(noise(),2500,9000)*0.3
    return norm(norm(out)*0.7+norm(bed)*0.5*slow(0.03,0.75,1.0)[:,None])
def creek():
    b=filt(noise(),300,2800); am=filt(rng.random((N,2))*1.0,hi=8)
    return norm(b*(0.4+am*3))
def frogs():
    out=np.zeros((N,2)); tt=3.0
    while tt<L-3:
        f=rng.uniform(280,460); reps=rng.integers(2,6); p=rng.uniform(0,1)
        for r in range(reps):
            n=int(SR*0.12); x=np.arange(n)/SR
            s=np.sin(2*np.pi*f*x)*np.sin(np.pi*x/0.12)*(0.6+0.4*np.sign(np.sin(2*np.pi*55*x)))
            i=int((tt+r*0.32)*SR); out[i:i+n,0]+=s*np.cos(p*np.pi/2); out[i:i+n,1]+=s*np.sin(p*np.pi/2)
        tt+=rng.uniform(5,14)
    return norm(filt(out,hi=1200))
def clock():
    out=np.zeros((N,2)); n=int(SR*0.02); x=np.arange(n)/SR
    s=filt(np.random.default_rng(1).standard_normal(n),2000,6000)*np.exp(-x*400)
    for k in range(L):
        i=k*SR; out[i:i+n]+=s[:,None]*(1.0 if k%2 else 0.8)
    return norm(out)
v=sys.argv[1]
if v=='5':
    body,wash=waves(); br=breeze(); cr=creak()
    save('m5a.wav',loopify(0.75*body+0.25*wash+0.30*br+0.06*cr))
    save('m5b.wav',loopify(0.85*body+0.45*wash+0.12*br))
    save('m5c.wav',loopify(filt(0.8*body+0.2*wash,hi=1400)*1.0+0.15*br),0.5)
elif v=='6':
    rain=np.load('rain_layer.npy')[:N]; fire=np.load('fire_layer.npy'); fire=np.resize(fire,(N,2))
    rain=np.vstack([rain,rain])[:N] if len(rain)<N else rain
    heavy=norm(rain)+0.35*norm(filt(noise(),hi=2500))
    th=np.zeros(N)
    for tt in [40,140,250,330,430,530]:
        n=int(SR*8); x=np.arange(n)/SR; s=filt(rng.standard_normal(n),hi=160)*np.exp(-x*0.6)*(1-np.exp(-x*2)); th[int(tt*SR):int(tt*SR)+n]+=s
    th=norm(th)[:,None]*np.array([1.0,0.9])
    save('m6a.wav',loopify(norm(rain)))
    save('m6b.wav',loopify(norm(heavy)*0.9+0.35*th))
    save('m6c.wav',loopify(filt(norm(rain),hi=1500)*0.8+0.28*filt(norm(fire),hi=5000)+0.03*clock()),0.5)
elif v=='7':
    lv=leaves(); rain=np.load('rain_layer.npy'); rain=np.resize(rain,(N,2)); cr=creek(); fr=frogs()
    save('m7a.wav',loopify(0.8*lv+0.4*filt(norm(rain),hi=3000)))
    save('m7b.wav',loopify(0.9*lv+0.25*cr))
    save('m7c.wav',loopify(filt(0.8*lv,hi=3500)+0.2*filt(cr,hi=1500)+0.08*fr),0.5)
print('ok',v)
