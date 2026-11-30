import numpy as np, scipy.signal as ss, wave
SR=44100; L=600; N=SR*L; rng=np.random.default_rng(21); t=np.arange(N)/SR
def bp(x,lo,hi,o=2): b,a=ss.butter(o,[lo/(SR/2),hi/(SR/2)],'band'); return ss.lfilter(b,a,x,axis=0)
def lp(x,f): b,a=ss.butter(2,f/(SR/2)); return ss.lfilter(b,a,x,axis=0)
def slow(rate):
    k=max(2,int(L*rate)); v=rng.random(k+3); return np.interp(np.linspace(0,k,N),np.arange(k+3),v)
inten=0.6+0.4*lp(slow(0.03),0.05)/1.0
# steady rain bed (pink-ish noise)
w=rng.standard_normal((N,2)); b,a=ss.butter(1,3000/(SR/2)); bed=ss.lfilter(b,a,w,axis=0)*0.6+bp(w,4000,11000)*0.25
bed*=inten[:,None]
# drops on tin roof: metallic pings (resonant), dense
roof=np.zeros((N,2))
nd=int(L*45)
for tt in rng.uniform(0,L-0.05,nd):
    n=int(SR*0.04); tt_=np.arange(n)/SR; f=rng.uniform(1800,5200)
    s=np.sin(2*np.pi*f*tt_)*np.exp(-tt_*rng.uniform(90,180))*0.5+rng.standard_normal(n)*np.exp(-tt_*900)*0.5
    a_=np.exp(rng.normal(-2.2,0.6))*np.interp(tt,t[::SR],inten[::SR]); p=rng.uniform(0,1); i=int(tt*SR)
    roof[i:i+n,0]+=s*a_*np.cos(p*np.pi/2); roof[i:i+n,1]+=s*a_*np.sin(p*np.pi/2)
# gutter drips: slow, rhythmic-ish heavier drops
drip=np.zeros((N,2)); tt=0.5
while tt<L-1:
    n=int(SR*0.12); tt_=np.arange(n)/SR; f=rng.uniform(600,1100)
    s=np.sin(2*np.pi*f*(1+2*tt_)*tt_)*np.exp(-tt_*35)
    i=int(tt*SR); drip[i:i+n,0]+=s*0.25; drip[i:i+n,1]+=s*0.18
    tt+=rng.uniform(0.9,1.8)
# distant thunder: rare, soft, low
th=np.zeros(N)
for tt in rng.uniform(20,L-20,int(L/75)):
    n=int(SR*7); tt_=np.arange(n)/SR
    s=lp(rng.standard_normal(n),180)*np.exp(-tt_*0.7)*(1-np.exp(-tt_*3))
    i=int(tt*SR); th[i:i+n]+=s
th=th/np.abs(th).max()
def norm(x): return x/np.abs(x).max()
mix=0.55*norm(bed)+0.35*norm(roof)+0.15*norm(drip)+0.30*np.stack([th,np.roll(th,400)],1)
mix=np.tanh(mix*1.3)
f=SR*3; wv=np.linspace(0,1,f)[:,None]; mix[:f]=mix[:f]*wv+mix[-f:]*(1-wv); mix=mix[:-f]
np.save('rain_layer.npy',mix.astype(np.float32))
def save(name,m):
    m=m/np.abs(m).max()*0.6
    with wave.open(name,'wb') as w_: w_.setnchannels(2); w_.setsampwidth(2); w_.setframerate(SR); w_.writeframes((m*32767).astype('<i2').tobytes())
# scenes: verandah (outside, full), window (inside, muffled + stove crackle), asleep (soft, muffled, thinning)
fire=np.load('fire_layer.npy'); n=min(len(fire),len(mix))
save('mix_v3a.wav',mix[:n])
save('mix_v3b.wav',lp(mix[:n],2500)*0.9+0.25*lp(fire[:n],4000))
save('mix_v3c.wav',lp(mix[:n],1800)*0.8)
print('ok')
