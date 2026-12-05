import numpy as np, sys
sys.argv=['x','0','4']; exec(open('snd5.py').read().split("v=sys.argv[1]")[0])
def rail(muff=1.0):
    out=np.zeros((N,2)); tt=0.5; per_=1.15
    while tt<L-1:
        for d,a in [(0,1.0),(0.11,0.8),(per_*0.55,0.7),(per_*0.55+0.11,0.6)]:
            n=int(SR*0.09); x=np.arange(n)/SR
            s=(rng.standard_normal(n)*np.exp(-x*60)+np.sin(2*np.pi*rng.uniform(90,130)*x)*np.exp(-x*30))*a*rng.uniform(0.8,1.1)
            i=int((tt+d)*SR); out[i:i+n,0]+=s; out[i:i+n,1]+=s*0.9
        tt+=per_*rng.uniform(0.98,1.02)
    return norm(filt(out,hi=900*muff))
def hum():
    h=filt(noise(),hi=180)*1.0+filt(noise(),60,400)*0.4
    return norm(h*slow(0.05,0.8,1.0)[:,None])
def crickets():
    out=np.zeros((N,2))
    for c in range(6):
        f=rng.uniform(3800,5200); pan=rng.random(); rate=rng.uniform(2.5,4)
        env=(np.sin(2*np.pi*rate*t+rng.random()*6)>0.3)*(np.sin(2*np.pi*45*t)>0)
        s=np.sin(2*np.pi*f*t)*env*slow(0.02,0.2,1.0)
        out[:,0]+=s*np.cos(pan*np.pi/2); out[:,1]+=s*np.sin(pan*np.pi/2)
    return norm(out)
r=rail(); h=hum(); br=breeze()
save('m4a.wav',loopify(0.55*r+0.45*h+0.15*br))
save('m4b.wav',loopify(0.35*rail(0.6)+0.2*h+0.45*br+0.12*crickets()))
save('m4c.wav',loopify(filt(0.45*r+0.5*h,hi=600)),0.5)
print('ok')
