# Turns the CC0 photographs into square texture maps.
import cv2, numpy as np
T='tex/'
im=cv2.imread('/tmp/a/tex/src_Cross_s.jpg')
hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); m=((hsv[...,1]>150)).astype(np.uint8)
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((9,9)))
n,l,st,ce=cv2.connectedComponentsWithStats(m)
ids=sorted(range(1,n),key=lambda i:-st[i,4])[:2]
for k,i in enumerate(ids):
    cs,_=cv2.findContours((l==i).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    (cx,cy),(a,b),ang=cv2.fitEllipse(max(cs,key=len)); print(k,cx,cy,a,b,ang,st[i])
    S=1024; g=np.linspace(-1,1,S)*0.90; X,Y=np.meshgrid(g,g); th=np.deg2rad(ang)
    ex=X*a/2; ey=Y*b/2
    mx=(cx+ex*np.cos(th)-ey*np.sin(th)).astype(np.float32); my=(cy+ex*np.sin(th)+ey*np.cos(th)).astype(np.float32)
    o=cv2.remap(im,mx,my,cv2.INTER_CUBIC)
    hv=cv2.cvtColor(o,cv2.COLOR_BGR2HSV); hi=((hv[...,2]>205)&(hv[...,1]<120)).astype(np.uint8)*255
    hi=cv2.dilate(hi,np.ones((5,5))); o=cv2.inpaint(o,hi,5,cv2.INPAINT_TELEA)
    cv2.imwrite(T+f'tomato{k}.jpg',o,[1,93])
z=cv2.imread('/tmp/a/tex/src_Zwiebel.jpg'); o=cv2.imread('/tmp/a/tex/src_Onion_r.jpg'); print('sizes',z.shape,o.shape)
def tile(p,S=1024,b=.25):
    p=cv2.resize(p,(int(S*(1+b)),)*2).astype(np.float32); low=cv2.GaussianBlur(p,(0,0),S*.12); p=np.clip(p-low+low.mean((0,1)),0,255)
    k=int(S*b); a=np.linspace(0,1,k)[None,:,None]
    q=p[:,:S].copy(); q[:,:k]=p[:,:k]*a+p[:,S:S+k]*(1-a)
    r=q[:S].copy(); a=a.transpose(1,0,2); r[:k]=q[:k]*a+q[S:S+k]*(1-a); return r.astype(np.uint8)
s=z.shape[1]/900; c=z[int(680*s):int(790*s),int(160*s):int(400*s)]; cv2.imwrite('/tmp/a/tex/crop_z.jpg',cv2.resize(c,(500,500)))
c3=z[int(1090*s):int(1330*s) if 1330*s<z.shape[0] else None,int(130*s):int(700*s)]; cv2.imwrite('/tmp/a/tex/crop_s.jpg',cv2.resize(c3,(500,500)))
s=o.shape[1]/900
c=o[int(372*s):int(470*s),int(437*s):int(489*s)]; cv2.imwrite('/tmp/a/tex/crop_o.jpg',cv2.resize(c,(500,900)))
cv2.imwrite(T+'batter.jpg',tile(c))
b=cv2.imread(T+'bunscan.jpg'); n=b.shape[0]; b=b[int(.02*n):int(.2*n),int(.03*n):int(.17*n)]; cv2.imwrite(T+'crust.jpg',tile(b))
