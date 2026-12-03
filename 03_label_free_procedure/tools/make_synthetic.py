# Synthetic WESAD/DaLiA-format pickles for the self-test only (no real data).
# usage: python tools/make_synthetic.py <out_root> <wesad|dalia> <minutes>
import numpy as np, pickle, os, sys
root=sys.argv[1]; ds=sys.argv[2]; minutes=float(sys.argv[3])
subs=["S2","S3","S4","S5","S6","S7","S8","S9","S10","S11","S13","S14","S15","S16","S17"] if ds=="wesad" else [f"S{i}" for i in range(1,16)]
for si,s in enumerate(subs):
    rng=np.random.default_rng(si); T=minutes*60
    t64=np.arange(int(T*64))/64
    # HR: low at start, rising later (scripted protocol), subject offset
    hr=70+10*(si%4)+25*(t64>T*0.35)+15*np.sin(2*np.pi*t64/400)+3*rng.standard_normal()
    ph=np.cumsum(hr/60/64)*2*np.pi
    burst=(np.sin(2*np.pi*t64/250)>0.7).astype(float)
    ppg=np.sin(ph)+0.3*np.sin(2*ph)+0.3*rng.standard_normal(len(t64))+burst*np.sin(2*np.pi*1.7*t64)
    t32=np.arange(int(T*32))/32; b32=(np.sin(2*np.pi*t32/250)>0.7).astype(float)
    acc=0.2*rng.standard_normal((len(t32),3))+b32[:,None]*np.sin(2*np.pi*1.7*t32)[:,None]
    nwin=int((T-8)//2)+1
    if ds=="wesad":
        fs=700; n=int(T*fs); ecg=0.02*rng.standard_normal(n)
        beats=[]; tb=0.5
        while tb<T-1:
            beats.append(tb); tb+=60/np.interp(tb,t64,hr)
        tt=np.arange(-0.05,0.05,1/fs); q=np.exp(-(tt/0.012)**2)
        for b in beats:
            i=int(b*fs); ecg[i-35:i-35+len(q)]+=q
        lab=np.zeros(n,int); lab[:int(n*0.3)]=1; lab[int(n*0.35):int(n*0.6)]=2; lab[int(n*0.65):]=3
        d={"signal":{"wrist":{"BVP":ppg[:,None],"ACC":acc},"chest":{"ECG":ecg[:,None]}},"label":lab,"subject":s}
    else:
        lab=np.array([hr[int(2*k*64):int((2*k+8)*64)].mean() for k in range(nwin)])
        act=np.where(np.sin(2*np.pi*np.arange(int(T*4))/4/250)>0.7,7,1)
        d={"signal":{"wrist":{"BVP":ppg[:,None],"ACC":acc}},"label":lab,"activity":act[:,None],"subject":s}
    os.makedirs(os.path.join(root,s),exist_ok=True)
    pickle.dump(d,open(os.path.join(root,s,s+".pkl"),"wb"))
print("ok",ds)
