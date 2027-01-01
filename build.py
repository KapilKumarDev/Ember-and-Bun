# Ember & Bun - models every part of the burger, the bottle, the set and saves film.blend
import bpy, numpy as np, math, os, sys
from mathutils import Vector
HERE=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TEX=os.path.join(HERE,'tex')
rng=np.random.default_rng(7)
bpy.ops.wm.read_factory_settings(use_empty=True)
S=bpy.context.scene
# ---------- numpy noise
_p=np.random.default_rng(3).permutation(256); _p=np.concatenate([_p]*3)
_g=np.random.default_rng(4).normal(size=(256,3)); _g/=np.linalg.norm(_g,axis=1)[:,None]
def perlin(P):
    I=np.floor(P).astype(int); F=P-I; I&=255; U=F*F*F*(F*(F*6-15)+10); out=0
    for dx in (0,1):
        for dy in (0,1):
            for dz in (0,1):
                h=_p[_p[_p[(I[:,0]+dx)&255]+((I[:,1]+dy)&255)]+((I[:,2]+dz)&255)]
                d=(_g[h]*(F-np.array([dx,dy,dz]))).sum(1)
                out=out+d*(U[:,0] if dx else 1-U[:,0])*(U[:,1] if dy else 1-U[:,1])*(U[:,2] if dz else 1-U[:,2])
    return out*1.5
def fbm(P,o=4,g=.5):
    a=1;s=0
    for k in range(o): s=s+a*perlin(P*2**k+k*17.3); a*=g
    return s
_j=np.random.default_rng(5).random((256,3))
def worley(P):
    I=np.floor(P).astype(int); f1=np.full(len(P),9.); f2=f1.copy()
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            for dz in (-1,0,1):
                C=I+np.array([dx,dy,dz]); h=_p[_p[_p[C[:,0]&255]+(C[:,1]&255)]+(C[:,2]&255)]
                d=np.linalg.norm(C+_j[h]-P,axis=1); n=d<f1; f2=np.where(n,f1,np.minimum(f2,d)); f1=np.where(n,d,f1)
    return f1,f2
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
# ---------- mesh helpers
def mesh(name,V,F,mat=None,uv=None,smooth=True):
    m=bpy.data.meshes.new(name); m.from_pydata(V.tolist() if hasattr(V,'tolist') else V,[],F.tolist() if hasattr(F,'tolist') else F); m.update()
    if smooth: m.shade_smooth()
    if uv is not None:
        l=m.uv_layers.new(name='UVMap'); vi=np.empty(len(m.loops),int); m.loops.foreach_get('vertex_index',vi); l.data.foreach_set('uv',uv[vi].astype(np.float32).ravel())
    o=bpy.data.objects.new(name,m); S.collection.objects.link(o)
    if mat: m.materials.append(mat)
    return o
def grid_faces(nu,nv,wrap=True):
    a=np.arange(nu-1)[:,None]*nv; j=np.arange(nv if wrap else nv-1)[None]; k=(j+1)%nv
    return np.stack([a+j,a+nv+j,a+nv+k,a+k],-1).reshape(-1,4)
def resample(pr,n):
    pr=np.asarray(pr,float); d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pr,axis=0),axis=1))]; t=np.linspace(0,d[-1],n)
    return np.stack([np.interp(t,d,pr[:,i]) for i in range(2)],1)
def revolve(pr,nt,R=None):
    th=np.linspace(0,2*np.pi,nt,endpoint=False); r=np.maximum(pr[:,0],1e-4)[:,None]*(np.ones(nt) if R is None else R(th))[None]
    V=np.stack([r*np.cos(th),r*np.sin(th),np.repeat(pr[:,1][:,None],nt,1)],-1).reshape(-1,3); F=grid_faces(len(pr),nt)
    a,b,c=V[F[:,0]],V[F[:,1]],V[F[:,2]]; e=V[F[:,3]]; vol=(np.cross(c-a,e-b)*((a+c)/2-[0,0,V[:,2].mean()])).sum()
    return V,(F if vol>0 else F[:,::-1])
def normals(V,F):
    n=np.cross(V[F[:,2]]-V[F[:,0]],V[F[:,3]]-V[F[:,1]]); N=np.zeros_like(V)
    for k in range(4): np.add.at(N,F[:,k],n)
    return N/np.maximum(np.linalg.norm(N,axis=1),1e-12)[:,None]
def disc(R,h,rnd,n):   # rounded slab outline, top centre -> bottom centre
    a=np.linspace(np.pi/2,-np.pi/2,24); e=np.stack([R-rnd+rnd*np.cos(a),h/2+(h/2)*np.sin(a)],1)
    return resample(np.r_[[[0,h]],e,[[0,0]]],n)
# ---------- materials
def mat(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; nt=m.node_tree; return m,nt,nt.nodes['Principled BSDF']
def N(nt,t,**k):
    n=nt.nodes.new(t)
    for a,b in k.items():
        if a.startswith('_'): n.inputs[a[1:].replace('_',' ')].default_value=b
        else: setattr(n,a,b)
    return n
def ramp(nt,src,stops):
    r=N(nt,'ShaderNodeValToRGB'); e=r.color_ramp.elements
    while len(e)<len(stops): e.new(.5)
    for q,(p,c) in zip(e,stops): q.position=p; q.color=(*c,1)
    nt.links.new(src,r.inputs[0]); return r.outputs[0]
def img(nt,f,cs='sRGB',scale=1,box=True,vec='Object',loc=None):
    t=N(nt,'ShaderNodeTexImage'); t.image=bpy.data.images.load(os.path.join(TEX,f),check_existing=True); t.image.colorspace_settings.name=cs
    c=N(nt,'ShaderNodeTexCoord'); mp=N(nt,'ShaderNodeMapping'); mp.inputs['Scale'].default_value=(scale,)*3
    if loc: mp.inputs['Location'].default_value=loc
    if box and vec=='Object': t.projection='BOX'; t.projection_blend=.3
    nt.links.new(c.outputs[vec],mp.inputs[0]); nt.links.new(mp.outputs[0],t.inputs[0]); return t.outputs[0]
def mix(nt,a,b,fac,mode='MIX'):
    m=N(nt,'ShaderNodeMix',data_type='RGBA',blend_type=mode)
    for s,v in ((m.inputs[0],fac),(m.inputs[6],a),(m.inputs[7],b)):
        if hasattr(v,'is_output'): nt.links.new(v,s)
        else: s.default_value=v if not isinstance(v,tuple) else (*v,1)
    return m.outputs[2]
def noise(nt,scale,detail=6,rough=.55,vec='Object'):
    c=N(nt,'ShaderNodeTexCoord'); n=N(nt,'ShaderNodeTexNoise',_Scale=scale,_Detail=detail,_Roughness=rough); nt.links.new(c.outputs[vec],n.inputs['Vector']); return n.outputs['Fac']
def bump(nt,h,dist,strength=1,normal=None):
    b=N(nt,'ShaderNodeBump',_Strength=strength,_Distance=dist); nt.links.new(h,b.inputs['Height'])
    if normal: nt.links.new(normal,b.inputs['Normal'])
    return b.outputs[0]
def setp(b,**k):
    for a,v in k.items(): b.inputs[a.replace('_',' ')].default_value=v
def attr(nt,n): a=N(nt,'ShaderNodeAttribute',attribute_name=n); return a.outputs['Fac']
def put_attr(o,n,v): o.data.attributes.new(n,'FLOAT','POINT').data.foreach_set('value',np.asarray(v,np.float32))
def bun_mat(name,dark,mid,pale):
    m,nt,b=mat(name); L=nt.links.new
    bk=attr(nt,'bake'); n=noise(nt,2.2,5); a=N(nt,'ShaderNodeMath',operation='MULTIPLY_ADD'); L(n,a.inputs[0]); a.inputs[1].default_value=.5; s=N(nt,'ShaderNodeMath',operation='SUBTRACT'); L(bk,s.inputs[0]); s.inputs[1].default_value=.25; L(s.outputs[0],a.inputs[2])
    col=ramp(nt,a.outputs[0],[(0,pale),(.38,mid),(.95,dark)])
    cr=img(nt,'crust.jpg',scale=.55); col=mix(nt,col,cr,.35,'OVERLAY')
    cut=attr(nt,'cut'); crumb=ramp(nt,noise(nt,9,8,.7),[(.35,(.30,.12,.035)),(.55,(.66,.38,.13)),(.7,(.86,.66,.36))]); L(mix(nt,col,crumb,cut),b.inputs['Base Color'])
    setp(b,Roughness=.34,Subsurface_Weight=.12,Subsurface_Scale=.06,Coat_Weight=.35,Coat_Roughness=.22); b.inputs['Subsurface Radius'].default_value=(1,.5,.25)
    rr=N(nt,'ShaderNodeMapRange'); L(cut,rr.inputs[0]); rr.inputs[3].default_value=.33; rr.inputs[4].default_value=.85; L(rr.outputs[0],b.inputs['Roughness'])
    L(bump(nt,noise(nt,38,6,.65),.010,.55,bump(nt,noise(nt,6,4),.03,.35)),b.inputs['Normal']); return m
brioche=bun_mat('brioche',(.23,.070,.014),(.55,.235,.055),(.80,.52,.22))
charcoal=bun_mat('charcoal bun',(.012,.010,.010),(.022,.019,.018),(.05,.043,.04))
def simple(name,col,**k):
    m,nt,b=mat(name); b.inputs['Base Color'].default_value=(*col,1); setp(b,**k); return m,nt,b
sesame,nt,b=simple('sesame',(.83,.66,.40),Roughness=.38,Subsurface_Weight=.3,Subsurface_Scale=.02)
nt.links.new(mix(nt,(.86,.70,.45),(.62,.36,.13),ramp(nt,N(nt,'ShaderNodeObjectInfo').outputs['Random'],[(.3,(0,0,0)),(1,(1,1,1))])),b.inputs['Base Color'])
# beef
beef,nt,b=mat('beef'); L=nt.links.new
cv=attr(nt,'cavity'); base=ramp(nt,cv,[(0,(.020,.006,.003)),(.35,(.095,.032,.012)),(.7,(.235,.088,.034)),(1,(.38,.165,.068))])
var=ramp(nt,noise(nt,5,8,.65),[(.3,(.35,.28,.25)),(.6,(1,1,1)),(.8,(1.35,1.1,.85))]); L(mix(nt,base,var,.9,'MULTIPLY'),b.inputs['Base Color'])
setp(b,Subsurface_Weight=.06,Subsurface_Scale=.03,Coat_Weight=.45,Coat_Roughness=.18,Specular_IOR_Level=.6)
r=N(nt,'ShaderNodeMapRange',_To_Min=.22,_To_Max=.7); L(noise(nt,14,6),r.inputs[0]); L(r.outputs[0],b.inputs['Roughness'])
L(bump(nt,noise(nt,42,8,.7),.018,.8,bump(nt,noise(nt,16,5),.03,.5)),b.inputs['Normal'])
# sliced american cheese + poured cheese
cheese,nt,b=simple('cheese slice',(.93,.43,.022),Roughness=.30,Subsurface_Weight=.25,Subsurface_Scale=.06,Coat_Weight=.35,Coat_Roughness=.12); b.inputs['Subsurface Radius'].default_value=(1,.38,.04)
nt.links.new(bump(nt,noise(nt,7,3),.012,.35),b.inputs['Normal'])
pour,nt,b=simple('cheese sauce',(.93,.45,.022),Roughness=.16,Subsurface_Weight=.25,Subsurface_Scale=.07,Coat_Weight=.5,Coat_Roughness=.05); b.inputs['Subsurface Radius'].default_value=(1,.38,.04)
nt.links.new(bump(nt,noise(nt,3.2,2),.03,.25),b.inputs['Normal'])
sauce,nt,b=simple('house sauce',(.74,.215,.016),Roughness=.17,Subsurface_Weight=.3,Subsurface_Scale=.05,Coat_Weight=.6,Coat_Roughness=.06); b.inputs['Subsurface Radius'].default_value=(1,.4,.2)
nt.links.new(ramp(nt,noise(nt,55,2),[(.68,(.74,.215,.016)),(.72,(.35,.05,.015))]),b.inputs['Base Color'])
# leaf
leaf,nt,b=mat('lettuce'); L=nt.links.new
e=attr(nt,'edge'); vein=attr(nt,'vein'); c=ramp(nt,e,[(0,(.60,.66,.24)),(.45,(.27,.44,.06)),(.8,(.085,.23,.018)),(1,(.045,.145,.012))]); c=mix(nt,c,(.62,.70,.30),vein)
c=mix(nt,c,ramp(nt,noise(nt,6,6),[(.3,(.55,.6,.5)),(.7,(1.2,1.2,1.1))]),.8,'MULTIPLY'); L(c,b.inputs['Base Color']); setp(b,Roughness=.33,Coat_Weight=.25,Coat_Roughness=.15)
tr=N(nt,'ShaderNodeBsdfTranslucent'); L(mix(nt,c,(1.3,1.6,.5),1.0,'MULTIPLY'),tr.inputs[0]); mx=N(nt,'ShaderNodeMixShader',_Fac=.35); L(b.outputs[0],mx.inputs[1]); L(tr.outputs[0],mx.inputs[2]); L(mx.outputs[0],nt.nodes['Material Output'].inputs[0])
nb=bump(nt,noise(nt,11,5,.6),.035,.7); L(nb,b.inputs['Normal']); L(nb,tr.inputs['Normal'])
# tomato
toms=[]
for k in (0,1):
    m,nt,b=mat(f'tomato{k}'); L=nt.links.new; t=img(nt,f'tomato{k}.jpg',vec='UV'); sk=attr(nt,'skin')
    dk=mix(nt,t,(.92,.80,.80),1.0,'MULTIPLY'); L(mix(nt,dk,(.52,.018,.008),sk),b.inputs['Base Color']); setp(b,Roughness=.16,Subsurface_Weight=.25,Subsurface_Scale=.06,Coat_Weight=.7,Coat_Roughness=.06); b.inputs['Subsurface Radius'].default_value=(1,.25,.12)
    g=N(nt,'ShaderNodeRGBToBW'); L(t,g.inputs[0]); L(bump(nt,g.outputs[0],.035,.6,bump(nt,noise(nt,24,3),.01,.4)),b.inputs['Normal']); toms.append(m)
# pickle
pick,nt,b=mat('pickle'); L=nt.links.new; t=img(nt,'cuke_col.jpg',vec='UV')
L(mix(nt,t,(.92,.82,.30),1.0,'MULTIPLY'),b.inputs['Base Color']); setp(b,Roughness=.2,Subsurface_Weight=.3,Subsurface_Scale=.05,Coat_Weight=.7,Coat_Roughness=.08)
g=N(nt,'ShaderNodeRGBToBW'); L(t,g.inputs[0]); L(bump(nt,g.outputs[0],.04,.6),b.inputs['Normal'])
# fried batter
batter,nt,b=mat('batter'); L=nt.links.new; t=img(nt,'batter.jpg',scale=.8); cv=attr(nt,'cavity')
c=mix(nt,t,ramp(nt,cv,[(0,(.36,.17,.05)),(.5,(.80,.50,.20)),(1,(1.1,.80,.42))]),1.0,'MULTIPLY'); c=mix(nt,c,(1.15,.86,.42),1.0,'MULTIPLY'); L(c,b.inputs['Base Color']); setp(b,Roughness=.45,Subsurface_Weight=.12,Subsurface_Scale=.04,Coat_Weight=.2,Coat_Roughness=.25)
L(bump(nt,noise(nt,48,8,.75),.016,.8),b.inputs['Normal'])
# set
def pbr(name,f,scale,tint,rmin,rmax,bd):
    m,nt,b=mat(name); L=nt.links.new; L(mix(nt,img(nt,f+'_diff_2k.jpg',scale=scale),tint,1.0,'MULTIPLY'),b.inputs['Base Color'])
    r=N(nt,'ShaderNodeMapRange',_To_Min=rmin,_To_Max=rmax); g=img(nt,f+'_rough_2k.jpg','Non-Color',scale); L(g,r.inputs[0]); L(r.outputs[0],b.inputs['Roughness']); L(bump(nt,img(nt,f+'_disp_2k.jpg','Non-Color',scale),bd,.6),b.inputs['Normal']); return m
slate,nt,b=mat('slate'); L=nt.links.new; L(ramp(nt,noise(nt,.9,9,.62),[(.3,(.0030,.0022,.0018)),(.7,(.0085,.0062,.005))]),b.inputs['Base Color']); r=N(nt,'ShaderNodeMapRange',_To_Min=.42,_To_Max=.80); L(noise(nt,1.7,7,.6),r.inputs[0]); L(r.outputs[0],b.inputs['Roughness']); setp(b,Specular_IOR_Level=.16); L(bump(nt,noise(nt,3.5,8,.65),.03,.35),b.inputs['Normal']); wood=pbr('charred wood','dark_wood',.30,(.30,.22,.17),.32,.75,.03)
wall,nt,b=simple('backdrop',(.022,.014,.010),Roughness=.95); setp(b,Specular_IOR_Level=.1)
# ---------- parts (each origin = its own base centre)
def crown(name,m,seeds=True,seed=0):
    a=np.linspace(0,1,120); up=np.stack([1.08*np.sin(a*np.pi/2)**.92,.20+.56*np.cos(a*np.pi/2)**.86],1); lo=np.linspace(0,np.pi/2,20); dn=np.stack([1.00+.08*np.cos(lo),.20-.17*np.sin(lo)],1)
    pr=resample(np.r_[up,dn[1:],[[.95,0]],[[0,.015]]],260); V,F=revolve(pr,360,lambda t:1+.012*np.sin(2*t+1+seed)+.010*np.sin(3*t+seed)+.006*np.sin(7*t))
    n=normals(V,F); V=V+n*(.022*fbm(V*1.5+seed,3))[:,None]+n*(.004*fbm(V*7,3))[:,None]
    o=mesh(name,V,F,m); i=np.repeat(np.arange(260),360); r=np.hypot(V[:,0],V[:,1]); under=(n[:,2]<-.6)&(V[:,2]<.06)
    put_attr(o,'bake',np.clip(ss(.02,.62,V[:,2]),0,1)); put_attr(o,'cut',ss(.99,.93,r)*under)
    if seeds:
        a=np.linspace(0,np.pi,14); sp=np.stack([.5*np.sin(a)**1.0*(1-.35*np.cos(a)),-np.cos(a)],1); sv,sf=revolve(sp,14); sv=sv@np.array([[0,0,1],[0,1,0],[1,0,0]]).T*np.array([.050,.052,.030]); sm=mesh(name+' seed',sv,sf,sesame).data; bpy.data.objects.remove(bpy.data.objects[name+' seed'])
        R=np.random.default_rng(11+seed); pts=[]; cand=np.where((V[:,2]>.36)&(n[:,2]>.2))[0]
        for i in R.permutation(cand):
            z=V[i,2]
            if R.random()>ss(.30,.60,z)*.9+.1: continue
            if all(np.linalg.norm(V[i]-V[j])>.098 for j in pts): pts.append(i)
            if len(pts)>=190: break
        for i in pts:
            q=Vector(n[i]).to_track_quat('Z','Y'); s=bpy.data.objects.new('seed',sm); S.collection.objects.link(s); s.parent=o; s.location=Vector(V[i])+Vector(n[i])*.004
            s.rotation_mode='QUATERNION'; from mathutils import Quaternion; s.rotation_quaternion=q@Quaternion((0,0,1),R.random()*6.28)@Quaternion((0,1,0),R.normal()*.18); k=R.uniform(.85,1.12); s.scale=(k,k*R.uniform(.9,1.1),k)
    return o
def heel(name,m):
    a=np.linspace(0,np.pi/2,20); pr=np.r_[[[0,.32]],[[.96,.32]],np.stack([.96+.07*np.sin(a),.25+.07*np.cos(a)],1),np.stack([.93+.10*np.cos(a),.12-.12*np.sin(a)],1),[[0,0]]]
    V,F=revolve(resample(pr,150),300,lambda t:1+.012*np.sin(3*t+2)+.008*np.sin(5*t)); n=normals(V,F); V=V+n*(.02*fbm(V*2+5,3))[:,None]; o=mesh(name,V,F,m); r=np.hypot(V[:,0],V[:,1])
    put_attr(o,'bake',ss(.34,.0,V[:,2])*.65+.08); put_attr(o,'cut',(n[:,2]>.6)*ss(1.0,.95,r)); return o
def patty(name,seed):
    q=np.random.default_rng(seed); ph=q.random(6)*6.28
    def R(t): 
        P=np.stack([np.cos(t)*2.2+seed*3,np.sin(t)*2.2,0*t],1); return 1.09+.07*fbm(P,5,.6)
    V,F=revolve(disc(1,.21,.10,230),1100,R); n=normals(V,F); r=np.hypot(V[:,0],V[:,1]); P=V+np.array([seed*5.,0,0])
    w=P+.06*np.stack([fbm(P*4,2),fbm(P*4+9,2),fbm(P*4+31,2)],1)
    f1,f2=worley(w*7.5); g1,g2=worley(w*17); peb=ss(0,.45,f2-f1); peb2=ss(0,.45,g2-g1); big=fbm(P*2.6,4); e=ss(.72,1.02,r)
    d=.050*(peb-.6)*(1-.45*f1)+.020*(peb2-.5)+.045*big; d*=.55+.75*e; d-=.07*np.clip(-fbm(P*5+40,3)-.28,0,1)*e*2
    V=V+n*d[:,None]; V[:,2]-=ss(.95,1.2,r)*.035; o=mesh(name,V,F,beef); put_attr(o,'cavity',np.clip(.12+.55*peb*(.5+.5*peb2)+.5*big+.12,0,1)); return o
def lettuce(name,seed):
    nr,nt_=150,1000; q=np.random.default_rng(seed); ph=q.random(9)*6.28; t=np.linspace(0,2*np.pi,nt_,endpoint=False); u=np.linspace(0.02,1,nr)
    C=np.stack([np.cos(t)*1.6+seed*4,np.sin(t)*1.6,0*t],1); Re=1.17+.10*fbm(C,3)+.018*np.sin(40*t+3*np.sin(5*t+ph[0]))
    U,T=np.meshgrid(u,t,indexing='ij'); r=U*Re[None]; P=np.stack([np.cos(T)*r,np.sin(T)*r,0*r],-1).reshape(-1,3); A=ss(.62,1.25,r); wob=4*fbm(C*1.3+7,3)
    z=A*(.095*np.sin(8*T+ph[1]+wob)+.06*np.sin(15*T+ph[2]+1.7*wob))+ss(.86,1.25,r)*(.045*np.sin(29*T+ph[3]+2*wob)+.022*np.sin(53*T+ph[4]))-.10*ss(.9,1.3,r)
    P[:,2]=z.ravel()+.018*fbm(P*5+seed,4); tt=T.ravel()+.10*A.ravel()*np.sin(15*T.ravel()+ph[5]); P[:,0],P[:,1]=np.cos(tt)*r.ravel(),np.sin(tt)*r.ravel()
    o=mesh(name,P,grid_faces(nr,nt_)[:,::-1],leaf); k=np.abs(((T*11/ (2*np.pi)+.25*fbm(P*1.5,2).reshape(T.shape))%1)-.5)*2*np.pi/11*r; v=np.exp(-(k/.010)**2)*ss(1.1,.4,r)*.8
    put_attr(o,'edge',np.clip(ss(.45,1.15,r)+.12*fbm(P*4,3).reshape(r.shape),0,1).ravel()); put_attr(o,'vein',v.ravel()); return o
def tomato(name,k,R=.56,seed=0):
    V,F=revolve(disc(R,.085,.03,90),220,lambda t:1+.02*np.sin(2*t+seed)+.012*np.sin(5*t+seed)); r=np.hypot(V[:,0],V[:,1]); n=normals(V,F); uv=V[:,:2]/(R*1.0)*.5*.99+.5; V=V+n*(.006*fbm(V*6+seed,3))[:,None]
    o=mesh(name,V,F,toms[k],uv); put_attr(o,'skin',ss(.965,.995,r/R)); return o
def pickle(name,c,seed):
    V,F=revolve(disc(.30,.05,.02,60),160,lambda t:1+.02*np.sin(3*t+seed)); cx=(.17,.5,.832)[c%3]; cy=1-(.17,.5,.835)[c//3]; uv=V[:,:2]/.30*.146+np.array([cx,cy]); r=np.hypot(V[:,0],V[:,1])
    V[:,2]+=.005*np.sin(V[:,0]*42)*ss(.32,.24,r)+.05*(V[:,0]**2-V[:,1]**2)*2; return mesh(name,V,F,pick,uv)
def ring(name,seed,R=.56,r0=.115):
    a=np.linspace(0,2*np.pi,150,endpoint=False); t=np.linspace(0,2*np.pi,700,endpoint=False); A,T=np.meshgrid(a,t,indexing='ij'); C=np.stack([np.cos(t)*2+seed*3,np.sin(t)*2,0*t],1); rr=r0*(1+.30*fbm(C,3))[None]; Rm=R*(1+.05*np.sin(2*t+seed)+.04*fbm(C*.7+5,2))[None]
    x=Rm+rr*np.cos(A)*1.0; V=np.stack([x*np.cos(T),x*np.sin(T),rr*np.sin(A)*.92],-1).reshape(-1,3); F=np.vstack([grid_faces(150,700),np.stack([149*700+np.arange(700),np.arange(700),(np.arange(700)+1)%700,149*700+(np.arange(700)+1)%700],1)])
    n=normals(V,F); 
    if (n*(V-np.stack([R*np.cos(T),R*np.sin(T),0*T],-1).reshape(-1,3))).sum()<0: F=F[:,::-1]; n=-n
    P=V+seed*7; f1,f2=worley(P*13+fbm(P*6,2)[:,None]*.6); g1,_=worley(P*30); d=.030*(.55-f1)+.012*(.5-g1)+.03*fbm(P*4,3); V=V+n*d[:,None]; o=mesh(name,V,F,batter); put_attr(o,'cavity',np.clip(.5+(d/.05),0,1)); return o
def slice_(name,seed,half=.97):
    n=150; g=np.linspace(-half,half,n); X,Y=np.meshgrid(g,g,indexing='ij'); q=.12  # rounded corners
    ax,ay=np.abs(X),np.abs(Y); cx=np.maximum(ax-(half-q),0); cy=np.maximum(ay-(half-q),0); cr=np.hypot(cx,cy); k=np.where((cx>0)&(cy>0),q/np.maximum(np.maximum(cx,cy)/np.maximum(np.maximum(cx,cy),1e-9)*q,1e-9),1)
    sq=np.maximum(cx,cy); f=np.where(cr>0,sq/np.maximum(cr,1e-9),1); X=np.sign(X)*((half-q)*(ax>half-q)+ax*(ax<=half-q)+cx*f); Y=np.sign(Y)*((half-q)*(ay>half-q)+ay*(ay<=half-q)+cy*f)
    r=np.hypot(X,Y)+1e-9; th=np.arctan2(Y,X); P=np.stack([X.ravel()*2+seed*4,Y.ravel()*2,0*X.ravel()],1); nz=fbm(P,3).reshape(X.shape)
    R0=1.05+.02*np.sin(3*th+seed); e=np.maximum(r-R0,0)*1.25; rb=.075; am=1.38; al=np.minimum(e/rb,am); rest=np.maximum(e-rb*am,0); rad=np.where(r>R0,R0+rb*np.sin(al)+rest*math.cos(am),r); zz=-(rb*(1-np.cos(al))+rest*math.sin(am))
    flat=np.stack([X,Y,.03*nz-.03*(r/1.2)**2],-1).reshape(-1,3); dr=np.stack([X/r*rad,Y/r*rad,zz+.022*nz],-1).reshape(-1,3)
    o=mesh(name,dr,grid_faces(n,n,False),cheese); o.shape_key_add(name='draped'); s=o.shape_key_add(name='flat'); s.data.foreach_set('co',flat.astype(np.float32).ravel()); so=o.modifiers.new('t','SOLIDIFY'); so.thickness=.042; so.offset=1; bv=o.modifiers.new('b','BEVEL'); bv.width=.017; bv.segments=3; bv.limit_method='ANGLE'; return o
crown('crown',brioche); heel('heel',brioche); patty('patty1',1); patty('patty2',2); slice_('slice1',1).rotation_euler.z=.55; slice_('slice2',2).rotation_euler.z=-.22
lettuce('leaf1',1); lettuce('leaf2',2)
for i in range(3): tomato(f'tomato{i}',i%2,.56,i)
for i in range(13): pickle(f'pickle{i}',i%9,i)
for i in range(6): ring(f'ring{i}',i)
# ---------- squeeze bottle, origin = nozzle tip, body up +Z
clear,nt,b=simple('bottle plastic',(.93,.86,.78),Roughness=.28,Subsurface_Weight=.0,Coat_Weight=.4,Coat_Roughness=.1,Transmission_Weight=.55,IOR=1.35)
L=nt.links.new; sp=N(nt,'ShaderNodeTexCoord'); xyz=N(nt,'ShaderNodeSeparateXYZ'); L(sp.outputs['Object'],xyz.inputs[0])
pr=[[.028,0],[.034,.02],[.05,.25],[.10,.62],[.125,.72],[.20,.75],[.40,.80],[.44,.85],[.44,1.0],[.41,1.03],[.42,1.08],[.47,1.18],[.48,1.35],[.48,2.55],[.46,2.66],[.40,2.72],[0,2.72]]
V,F=revolve(resample(pr,300),128); body=mesh('bottle',V[:, :],F,clear); 
capm,_,_=simple('bottle cap',(.20,.012,.005),Roughness=.32,Coat_Weight=.5,Coat_Roughness=.12)
body.data.materials.append(capm); z=np.array([V[f].mean(0)[2] for f in F]); body.data.polygons.foreach_set('material_index',(z<1.03).astype(np.int32))
V,F=revolve(resample([[0,1.06],[.44,1.10],[.445,2.3],[0,2.34]],80),96); o=mesh('bottle sauce',V,F,sauce); o.parent=body
from math import pi
lm,nt,b=mat('bottle label'); L=nt.links.new; t=N(nt,'ShaderNodeTexImage'); t.image=bpy.data.images.load(os.path.join(TEX,'label.png')); tc=N(nt,'ShaderNodeTexCoord'); L(tc.outputs['UV'],t.inputs[0]); L(t.outputs[0],b.inputs['Base Color']); setp(b,Roughness=.45)
th=np.linspace(-1.35,1.35,80); zz=np.array([1.42,2.42]); V=np.array([[.486*math.sin(a),-.486*math.cos(a),z] for z in zz for a in th]); uv=np.array([[i/79,k] for k in range(2) for i in range(80)]); mesh('label',V,grid_faces(2,80,False),lm,uv).parent=body
# ---------- set
V,F=revolve(resample([[0,0],[1.80,0],[1.84,-.02],[1.86,-.05],[1.86,-.13],[1.83,-.16],[0,-.16]],120),200); mesh('board',V,F,wood)
f=mesh('floor',np.array([[-40,-30,-.16],[40,-30,-.16],[40,30,-.16],[-40,30,-.16]],float),[[0,1,2,3]],slate); mesh('wall',np.array([[-40,14,-.2],[40,14,-.2],[40,14,30],[-40,14,30]],float),[[0,1,2,3]],wall)
font=bpy.data.fonts.load(os.path.join(TEX,'Anton.ttf'))
word,nt,b=mat('ember type'); L=nt.links.new; tc=N(nt,'ShaderNodeTexCoord'); xyz=N(nt,'ShaderNodeSeparateXYZ'); L(tc.outputs['Generated'],xyz.inputs[0])
n=noise(nt,1.6,6,.6); ad=N(nt,'ShaderNodeMath',operation='MULTIPLY_ADD'); L(n,ad.inputs[0]); ad.inputs[1].default_value=.55; sb=N(nt,'ShaderNodeMath',operation='SUBTRACT',); L(xyz.outputs['Y'],sb.inputs[0]); sb.inputs[1].default_value=.27; L(sb.outputs[0],ad.inputs[2])
c=ramp(nt,ad.outputs[0],[(0,(1,.20,.018)),(.45,(.78,.055,.004)),(1,(.30,.010,.001))]); L(c,b.inputs['Emission Color']); b.inputs['Base Color'].default_value=(.05,.02,.012,1); setp(b,Roughness=.4)
v=N(nt,'ShaderNodeAttribute',attribute_name='glow',attribute_type='OBJECT'); L(v.outputs['Fac'],b.inputs['Emission Strength'])
def text(name,body,lines=1):
    c=bpy.data.curves.new(name,'FONT'); c.body=body; c.font=font; c.align_x='CENTER'; c.extrude=.03; c.bevel_depth=.004; c.space_line=.70; c.materials.append(word); o=bpy.data.objects.new(name,c); S.collection.objects.link(o); o.rotation_euler=(pi/2,0,0); o['glow']=1.0; return o
text('w_brand','EMBER & BUN'); text('w_brand_p','EMBER\n& BUN'); text('w_sauce','SAUCED'); text('w_pour','DRENCHED')
em,nt,b=simple('spark',(0,0,0)); b.inputs['Emission Color'].default_value=(1,.27,.04,1); setp(b,Emission_Strength=14)
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1,radius=.011); sp=bpy.context.object; sp.data.materials.append(em); sp.name='spark0'
for i in range(1,46): o=bpy.data.objects.new(f'spark{i}',sp.data); S.collection.objects.link(o)
charcoal.use_fake_user=True
for m in ('sauce tube','sauce stream','cheese skin','cheese stream'):
    o=bpy.data.objects.new(m,bpy.data.meshes.new(m)); o.data.materials.append(sauce if 'sauce' in m else pour); S.collection.objects.link(o)
bpy.ops.file.pack_all(); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE,'film.blend')); print('SAVED',len(bpy.data.objects))
