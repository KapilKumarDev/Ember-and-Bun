# The poured cheese: a thickness field that runs down the burger's own silhouette (env.npy from film.py --mode env).
import numpy as np
from scipy import ndimage as nd
V=np.load('env.npy'); NT=768; D=2*np.pi*1.08/NT
r=np.hypot(V[:,0],V[:,1]); th=np.arctan2(V[:,1],V[:,0])%(2*np.pi); ti=(th/(2*np.pi)*NT).astype(int)%NT
# dome: highest point over (rho, theta)
nr=60; R=np.linspace(0,.96,nr); ri=np.clip((r/.96*(nr-1)).round().astype(int),0,nr-1); cr=(V[:,2]>1.45)&(r<.97)
Z=np.full((nr,NT),-1.); np.maximum.at(Z,(ri[cr],ti[cr]),V[cr,2]); Z[0]=Z[0].max()
def fill(A,bad):
    B=np.concatenate([A,A,A],1); b=np.concatenate([bad]*3,1); i=nd.distance_transform_edt(b,return_distances=False,return_indices=True); return B[tuple(i)][:,NT:2*NT]
Z=fill(Z,Z<0); Z=nd.gaussian_filter(Z,(3.0,14),mode=('nearest','wrap')); m_=Z.mean(1,keepdims=True); w=np.linspace(0,1,34)[:,None]; w=w*w*(3-2*w); Z[:34]=m_[:34]*(1-w)+Z[:34]*w; r_=R[:12]; k_=(m_[11,0]-m_[17,0])/(R[17]**2-R[11]**2); Z[:12]=(m_[11,0]+k_*(R[11]**2-r_**2))[:,None]
top=float(Z[0,0]); z1=Z[-1]
# side: furthest reach at each height
nz=170; zg=np.linspace(0,1.9,nz); zi=np.clip((V[:,2]/1.9*(nz-1)).round().astype(int),0,nz-1); E=np.zeros((nz,NT)); ok=(V[:,2]>-.02)&(V[:,2]<1.9); np.maximum.at(E,(zi[ok],ti[ok]),r[ok])
E=fill(E,E<.5); E=nd.median_filter(E,(3,5),mode='wrap'); E=nd.grey_closing(E,(22,9),mode='wrap'); E=nd.gaussian_filter(E,(3.0,5),mode=('nearest','wrap'))
NSm=450; P=np.zeros((NSm,NT,3)); ds=D
for j in range(NT):
    k=zg<z1[j]-.02; rr=E[k,j][::-1]; zz=zg[k][::-1]; q0=np.stack([R,Z[:,j]],1); q1=np.stack([rr,np.maximum(zz,.012)],1); e=rr[-1]; q2=np.stack([np.linspace(e+.01,e+.75,30),np.full(30,.006)],1)
    q=np.r_[q0,q1,q2]; d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]; t=np.arange(NSm)*ds; rh=np.interp(t,d,q[:,0]); zh=np.interp(t,d,q[:,1])
    if t[-1]>d[-1]: rh=rh+np.maximum(t-d[-1],0)
    P[:,j]=np.stack([rh,zh,0*rh],1)
P[...,0]=nd.gaussian_filter(P[...,0],(2.2,2.5),mode=('nearest','wrap')); P[...,1]=nd.gaussian_filter(P[...,1],(2.2,2.5),mode=('nearest','wrap')); P[0,:,0]=1e-3; P[0,:,1]=P[0,:,1].mean()
a=(np.arange(NT)+.5)/NT*2*np.pi; X=np.stack([P[...,0]*np.cos(a),P[...,0]*np.sin(a),P[...,1]],-1)
du=np.gradient(X,axis=0); dv=(np.roll(X,-1,1)-np.roll(X,1,1)); N=np.cross(du,dv); N/=np.linalg.norm(N,axis=2)[...,None]+1e-9; N[0]=(0,0,1)
if N[40,:,2].mean()<0: N=-N; N[0]=(0,0,1)
for c in range(3): N[...,c]=nd.gaussian_filter(N[...,c],(2,3),mode=('nearest','wrap'))
N/=np.linalg.norm(N,axis=2)[...,None]; N[0]=(0,0,1)
s=np.arange(NSm)*ds; rim=np.array([s[np.argmax(P[:,j,1]<1.36)] for j in range(NT)]).mean(); base=np.array([s[np.argmax(P[:,j,1]<.03)] for j in range(NT)]).mean(); print('apex',top,'rim',rim,'board',base)
# ---- drips
g=np.random.default_rng(14); n=14; A0=np.sort((np.arange(n)+g.uniform(-.30,.30,n))/n*2*np.pi)%(2*np.pi); W=g.uniform(.042,.10,n); LF=rim+g.uniform(.10,1.0,n)**1.0*(base-rim+.05); T0=g.uniform(13,26,n); TA=g.uniform(9,19,n)
# the camera side (-y) is art directed: long, short, longest, mid ...
front=[i for i in range(n) if abs(((A0[i]-1.5*np.pi+np.pi)%(2*np.pi))-np.pi)<1.45]
for k,i in enumerate(front): LF[i]=rim+[.50,1.02,.22,.74,1.06,.34,.62][k%7]*(base-rim); W[i]=[.066,.092,.046,.074,.104,.050,.070][k%7]
da=lambda i:((a-A0[i]+np.pi)%(2*np.pi))-np.pi
wav=.05*np.sin(3*a+.6)+.035*np.sin(5*a+2)+.02*np.sin(11*a+1)
SW=[(.030*np.sin(s*4.1+i*2.1)+.016*np.sin(s*9.7+i))*np.clip((s-rim)/.25,0,1) for i in range(n)]
F=88; H=np.zeros((F,NSm,NT),np.float16); SD=np.zeros((F,NSm,NT),np.float16); SS=s[:,None]; lerp=lambda t,p,q:np.clip((t-p)/(q-p),0,1)
for f in range(F):
    t=f+1.; g0=1-np.exp(-(t/11.)**1.15); L=(rim-.10)*g0+(.10*np.sin(4*a+1)+.06*np.sin(7*a))*g0*(1-g0)*2+wav*g0
    tips=[]; Ld=L.copy(); M2=np.zeros((NSm,NT),bool)
    for i in range(n):
        q=t-T0[i]; 
        if q<=0: continue
        grow=1-np.exp(-(q/TA[i])**1.25); l0=np.interp(A0[i],a,L); Li=l0+.02+(LF[i]-l0)*grow; x=da(i)/W[i]; Ld=np.maximum(Ld,L+.16*min(grow*3,1)*np.exp(-(x/1.9)**2)); x2=(da(i)[None]-SW[i][:,None])/(W[i]*(1-.22*np.clip((SS-l0)/.9,0,1)+.0*SS)); m2=np.abs(x2)<1
        M2|=m2&(SS<Li-W[i]*1.1*(1-np.sqrt(np.clip(1-x2**2,0,1)))); tips.append((i,Li,min(grow*2.5,1)))
    M=(SS<Ld[None])|M2; pad=60; MM=np.concatenate([M[:,-pad:],M,M[:,:pad]],1); MM=np.concatenate([np.ones((20,MM.shape[1]),bool),MM]); sd=nd.distance_transform_edt(MM)-nd.distance_transform_edt(~MM); sd=nd.gaussian_filter(sd,2.2)[20:,pad:-pad]; d=np.maximum(sd,0)*D
    side=np.clip((SS-rim*.75)/(rim*.4),0,1); Tm=.046+.040*side; w0=.060+.030*side; k=np.clip(d/w0,0,1); h=Tm*np.sqrt(1-(1-k)**2)
    for i,Li,gk in tips: h+=.052*gk*np.exp(-((SS-(Li-W[i]*.95))/(W[i]*1.05))**2-((da(i)[None]-SW[i][:,None])/(W[i]*.72))**2)*np.clip(d/.03,0,1)
    lip=np.exp(-((SS-(L[None]-.09))/.07)**2)*.022*np.clip(d/.05,0,1); h+=lip
    on=min(t/5.,1)*(1-lerp(t,60,80)); h+=(.105*np.exp(-(SS/.24)**2)+.010*np.sin(SS*46-t*1.25)*np.exp(-(SS/.40)**2))*on+.012*np.exp(-(SS/.60)**2)*min(t/20,1)
    h+=.010*np.sin(SS*9+3*np.sin(a*3)[None]-t*.12)*np.clip(d/.15,0,1)*(1-side)
    q_=np.clip(1-np.arange(40)/39,0,1)[:,None]; h[:40]=h[:40]*(1-q_)+h[:40].mean(1,keepdims=True)*q_; H[f]=h; SD[f]=np.clip(sd,-6,6)
np.savez_compressed('cheese.npz',P=X.astype(np.float32),N=N.astype(np.float32),h=H,sd=SD,top=top)
