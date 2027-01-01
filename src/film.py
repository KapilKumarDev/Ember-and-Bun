# Ember & Bun - the film. pose(f) places everything for frame f; nothing is keyframed.
#   blender -b film.blend -P src/film.py -- --cfg wide|tall --frames 0,40,80 | 0-383 [--step 2] --out DIR [--scale 50] [--samples 96] [--mode film|clean|cut|lineup|env]
import bpy, numpy as np, math, os, sys, json, argparse
from mathutils import Vector, Matrix, Euler
ap=argparse.ArgumentParser(); A=ap.add_argument
A('--cfg',default='wide');A('--frames',default='0');A('--step',type=int,default=1);A('--out',default='/tmp/out');A('--scale',type=int,default=100);A('--samples',type=int,default=96);A('--mode',default='film');A('--gpu',type=int,default=0);A('--shard',default='0/1')
a=ap.parse_args(sys.argv[sys.argv.index('--')+1:]); HERE=os.path.dirname(bpy.data.filepath); os.makedirs(a.out,exist_ok=True)
S=bpy.context.scene; O=bpy.data.objects; TALL=a.cfg=='tall'; pi=math.pi
A_END,B_END,LAST=107,263,383
def ss(x,p,q): t=min(max((x-p)/(q-p),0),1); return t*t*(3-2*t)
def ss5(x,p,q): t=min(max((x-p)/(q-p),0),1); return t*t*t*(t*(t*6-15)+10)
def lerp(p,q,t): return p+(q-p)*t
rnd=np.random.default_rng(21)
# ---- order in the stack: name -> resting base height
REST=dict(heel=0,leaf1=.375,leaf2=.40,tomato0=.455,tomato1=.475,tomato2=.49,patty1=.60,slice1=.825,patty2=.875,slice2=1.10,crown=1.30)
TOM=[(.50*math.cos(t),.50*math.sin(t)) for t in (-2.0,-.25,1.9)]; TILT=[(.05,.03),(-.05,.05),(0,-.05)]
PICK=[(-.62,-.50,.3),(.18,-.80,1.1),(.72,-.10,2.0),(-.30,.55,.7)]
GROUPS=[('leaf1','leaf2'),('tomato0','tomato1','tomato2'),('patty1',),('slice1',),('patty2',),('slice2',),('ring0','pickle0','pickle1','pickle2','pickle3'),('crown',)]
FLOAT=[.72,1.18,1.52,1.98,2.34,2.80,3.18,3.62]; YAW=[.5,-.9,.7,-1.2,-.6,1.4,.9,-.8]; TLT=[(.10,.05),(-.12,.10),(.13,-.07),(-.10,-.14),(-.09,.10),(.15,.07),(-.12,.08),(.12,-.09)]
DROP=[20+i*8.5 for i in range(8)]; FALL=10
EXPL=dict(heel=.06,leaf1=.72,leaf2=.76,tomato0=1.12,tomato1=1.14,tomato2=1.16,patty1=1.62,slice1=1.85,patty2=2.24,slice2=2.47,ring0=2.98,pickle0=2.93,pickle1=2.90,pickle2=2.95,pickle3=2.95,crown=3.48)
BASEROT={k:O[k].rotation_euler.z if k in ('slice1','slice2') else 0 for k in O.keys()}
def rest(n):
    if n.startswith('tomato'): i=int(n[-1]); return Vector((*TOM[i],REST[n])),(TILT[i][0],TILT[i][1],i*1.7)
    if n.startswith('pickle'): i=int(n[6:]); x,y,r=PICK[i]; return Vector((x,y,1.165)),((.04,-.05,r) if i else (-.05,.05,r))
    if n=='ring0': return Vector((.10,.02,1.245)),(.03,0,.4)
    return Vector((0,0,REST[n])),(0,0,BASEROT[n]+(1.3 if n=='leaf2' else 0))
def bounce(t,amp,w=.95,d=.22): return -amp*math.exp(-d*t)*math.sin(w*t) if t>0 else 0
# ---- sauce path (spiral on the top slice)
u=np.linspace(0,1,700); an=.6+u*2*pi*3.4; ra=.10+.80*u**.80; SP=np.stack([ra*np.cos(an)*(1+.03*np.sin(an*2.3)),ra*np.sin(an),0*u+1.185+.010*np.sin(an*5)],1)
SP[:,2]-=np.clip(ra-.78,0,1)*.15
def tube(P,R,nr=20,cap=True):
    P=np.asarray(P,float); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1)[:,None]+1e-9
    up=np.array([0,0,1.]) if abs(T[len(T)//2,2])<.8 else np.array([0,1.,0]); s=np.cross(T,up); s/=np.linalg.norm(s,axis=1)[:,None]+1e-9; q=np.cross(s,T); t=np.linspace(0,2*pi,nr,endpoint=False)
    V=(P[:,None]+R[:,None,None]*(np.cos(t)[None,:,None]*s[:,None]+np.sin(t)[None,:,None]*q[:,None])).reshape(-1,3); n=len(P)
    i=np.arange(n-1)[:,None]*nr; j=np.arange(nr)[None]; k=(j+1)%nr; return V,np.stack([i+j,i+k,i+nr+k,i+nr+j],-1).reshape(-1,4)
def setmesh(o,V,F):
    m=o.data; m.clear_geometry()
    if len(V)==0: o.hide_render=True; return
    o.hide_render=False; m.vertices.add(len(V)); m.vertices.foreach_set('co',np.asarray(V,np.float32).ravel()); m.loops.add(F.size); m.loops.foreach_set('vertex_index',F.astype(np.int32).ravel()); m.polygons.add(len(F)); m.polygons.foreach_set('loop_start',np.arange(0,F.size,4,dtype=np.int32)); m.update(calc_edges=True); m.shade_smooth()
def capped(P,R,k=12):   # rounded ends
    s=np.linspace(0,1,k); r0,r1=R[0],R[-1]; d0=P[0]-P[1]; d0=d0/np.linalg.norm(d0); d1=P[-1]-P[-2]; d1=d1/np.linalg.norm(d1)
    a=np.linspace(0,pi/2,k)[:-1]; h=P[0]+d0*(r0*np.cos(a))[:,None]; t=P[-1]+d1*(r1*np.cos(a[::-1]))[:,None]
    return np.r_[h,P,t],np.r_[np.maximum(r0*np.sin(a),1e-3),R,np.maximum(r1*np.sin(a[::-1]),1e-3)]
P0,P1=138,170                                   # piping
def tip(f):                                      # nozzle tip
    k=min(max((f-P0)/(P1-P0),0),1)*(len(SP)-1); i=int(k); p=Vector(SP[i]); on=Vector((p.x*.85+.02,p.y*.85-.02,1.56)); off=Vector((2.6,.9,6.0)); s=Vector((.25,.1,1.9))
    e=ss5(f,114,136); q=off.lerp(on,e)+Vector((0,0,.35*math.sin(e*pi)));  x=ss(f,P1+2,P1+18); return q.lerp(Vector((3.0,1.2,6.4)),x*x)
# ---- cheese: height field over the assembled burger, prepared by src/cheese.py
CH=None; cp=os.path.join(HERE,'cheese.npz')
if os.path.exists(cp) and a.mode!='env': CH=np.load(cp); CH={k:CH[k] for k in CH.files}
C0,C1=296,LAST                                   # first and last cheese frame
def cheese(f):
    sk,st=O['cheese skin'],O['cheese stream']; none=(np.zeros((0,3)),np.zeros((0,4),int))
    if CH is None or f<C0-9: setmesh(sk,*none); setmesh(st,*none); return
    top=CH['top']; fi=min(max(f-C0,0),len(CH['h'])-1)
    if f>=C0:
        h=CH['h'][fi].astype(float); sd=CH['sd'][fi].astype(float); ns,nt=h.shape
        # vertices just outside the flow snap onto its contour, so the hem is a clean curve
        gi=np.gradient(sd,axis=0); gj=(np.roll(sd,-1,1)-np.roll(sd,1,1))/2; gn=np.maximum(np.hypot(gi,gj),.25); I,J=np.meshgrid(np.arange(ns),np.arange(nt),indexing='ij'); out=np.where(sd<0,-sd,0); I2=np.clip(I+gi/gn*out,0,ns-1.001); J2=J+gj/gn*out
        i0=np.floor(I2).astype(int); j0=np.floor(J2).astype(int); fi_=(I2-i0)[...,None]; fj=(J2-j0)[...,None]; bl=lambda X:(X[i0,j0%nt]*(1-fj)+X[i0,(j0+1)%nt]*fj)*(1-fi_)+(X[i0+1,j0%nt]*(1-fj)+X[i0+1,(j0+1)%nt]*fj)*fi_
        V=bl(CH['P'])+bl(CH['N'])*np.where(sd<0,-.022,h)[...,None]; Q=(lambda i,j,k:np.stack([i+j,i+nt+j,i+nt+k,i+k],-1).reshape(-1,4))(np.arange(ns-1)[:,None]*nt,np.arange(nt)[None],(np.arange(nt)[None]+1)%nt); Q=Q[sd.ravel()[Q].max(1)>0]; setmesh(sk,V.reshape(-1,3),Q); hz=h[0].mean()
    else: setmesh(sk,*none); hz=0
    zb=top+hz-.05; zt=8.0; k=(f-(C0-9))/9.; lead=max(zb,lerp(7.0,zb,k)) ; thin=1-ss(f,346,364); tail=zt-(zt-zb)*max(0,(f-357)/8.)**1.6 if f>357 else zt
    if tail<=lead+.1: setmesh(st,*none); return
    z=np.linspace(tail,lead,170); w=.022*np.sin(z*2.3+f*.55)+.012*np.sin(z*5.1+f*.9); R=(.125+.055*np.clip((z-2.2)/4,0,1)+.012*np.sin(z*3.1+f*.7))*(.22+.78*thin); d=z-zb
    if f>=C0: R=R*(1+1.5*np.exp(-d/.085)); w=w*np.clip(d/.6,0,1)
    else: R=R*(1+.55*np.exp(-(z-lead-.1)**2/.03))
    P=np.stack([w,.5*w,z],1); setmesh(st,*(lambda PR:tube(*PR,40))(capped(P,R)))
# ---- loose pickles and onion rings that scatter (direction, reach, height, spin)
LOOSE=[('ring1',(-2.35,.3),1.9,(2.2,1.0,.8)),('ring2',(2.45,-.9),1.25,(1.5,-2.0,.6)),('ring3',(-1.55,-3.9),1.15,(1.9,.7,1.5)),('ring4',(1.35,2.4),2.75,(-1.4,1.7,.4)),('ring5',(2.1,-4.6),2.35,(1.2,2.1,-.8)),
 ('pickle4',(-1.70,-1.2),1.05,(3,1,0)),('pickle5',(1.75,.4),1.95,(1.6,2.8,.4)),('pickle6',(-2.85,-1.6),2.55,(-2.5,1.4,.7)),('pickle7',(.95,-4.9),.95,(2.2,-1.1,.3)),('pickle8',(2.95,.8),.72,(1.2,2.4,1)),('pickle9',(-2.15,1.9),.80,(2.8,-.6,1)),('pickle10',(-.95,-5.6),2.40,(1.4,2.2,.1)),('pickle11',(1.55,-2.0),2.85,(-2,1.8,.5)),('pickle12',(-1.45,1.2),2.95,(1.1,-2.7,.9))]
def loose(f):
    for i,(n,d,h,sp) in enumerate(LOOSE):
        o=O[n]; t=f-(112+(i%4)*1.5); o.hide_render=t<=0 or f>226
        if o.hide_render: continue
        k=TALL and .62 or 1; g=1-math.exp(-t/11.); drift=1+.0022*t; z=lerp(1.3,h,g)+.55*math.sin(min(t/26.,1)*pi)*.6-.0075*t; e=ss(f,188,222)
        o.location=(d[0]*k*g*drift*(1+.9*e),d[1]*g*drift,z-e*e*4.2); q=g*1.6+t*.012; o.rotation_euler=(sp[0]*q+i,sp[1]*q,sp[2]*q)
        s=ss(t,0,7); o.scale=(s,s,s)
rs=np.random.default_rng(5).random((60,6))
def sparks(f):
    for i in range(46):
        o=O[f'spark{i}']; r=rs[i]; life=(r[0]+f*(.0022+.0035*r[1]))%1; x=lerp(-3.6,3.6,r[2])*(TALL and .6 or 1); o.location=(x+.25*math.sin(f*.03+i),lerp(-4.5,3.6,r[3]),-.1+life*5.2); k=(.35+1.1*r[4]**2)*math.sin(life*pi)**.5; k*=1-ss(f,358,378); o.scale=(k,k,k*(1+r[5])); o.rotation_euler=(r[5],r[4]*2,0)
def pose(f):
    cr=ss5(f,108,130)*(1-ss5(f,180,206)); ex=ss5(f,186,216)*(1-ss5(f,264,298)); hov=ss(f,216,262)*(1-ss(f,264,290))
    for gi,g in enumerate(GROUPS):
        t=f-DROP[gi]; 
        for n in g:
            o=O[n]; p,r=rest(n); r=list(r); hz=p.z
            if f<=A_END and t<FALL:
                bob=.035*math.sin(f*.085+gi*1.3); q=max(t,0)/FALL; fl=FLOAT[gi]-.04*ss(t,-7,0)*0+bob*(1-q); off=p.z-min(rest(m)[0].z for m in g); z0=fl+off
                if n=='crown': z0=fl
                p.z=lerp(z0,hz,q*q); k=(1-q*q); wob=math.sin(f*.05+gi*2.1)*.05; r[0]+=(TLT[gi][0]+wob)*k; r[1]+=(TLT[gi][1]+wob*.7)*k; r[2]+=(YAW[gi]+f*.006)*k
            else:
                for j in range(gi,8):
                    tt=f-DROP[j]-FALL
                    if 0<tt<30: p.z+=bounce(tt,.030+.02*(j==7))*(.35+.65*hz/1.3)
            if n in('slice1','slice2'): o.data.shape_keys.key_blocks['flat'].value=0 if f>A_END else (1-ss(t,FALL-2,FALL+5))
            p.z+=ex*(EXPL[n]-hz)+ex*.035*math.sin(f*.09+gi*1.1); r[2]+=.22*(ex*(1 if gi%2 else -1)*.6+hov*(1 if gi%2 else -1)); r[0]+=ex*.035*(1 if gi%2 else -1)
            if gi==6 and cr>0:
                i=0 if n=='ring0' else int(n[6:])+1; d=[(-1.75,.7,1.30),(-2.0,-.9,.62),(1.9,-1.2,.35),(2.25,.3,.95),(-1.25,1.6,1.75)][i]; k=.72 if TALL else 1; p+=Vector((d[0]*k,d[1],d[2]))*cr+Vector((0,0,.5*math.sin(cr*pi))); r[0]+=cr*(1.1+i*.7); r[1]+=cr*(.5-i*.35)
            if n=='crown': p+=Vector((-.95*(.75 if TALL else 1),1.55,1.62))*cr; r[0]+=-.42*cr; r[1]+=-.38*cr
            if ex>0 and gi==1: i=int(n[-1]); p.x*=1+.10*ex; p.y*=1+.10*ex
            o.location=p; o.rotation_euler=r
    h=O['heel']; h.location=(0,0,ex*EXPL['heel']+sum(bounce(f-DROP[j]-FALL,.006) for j in range(8) if 0<f-DROP[j]-FALL<30)*0); h.rotation_euler=(0,0,0)
    # bottle + sauce
    b=O['bottle']; vis=112<f<P1+19; tp=tip(f)
    for n in('bottle','bottle sauce','label'): O[n].hide_render=not vis
    b.location=tp; w=ss(f,P0-4,P0)*(1-ss(f,P1,P1+4)); b.rotation_euler=(.10+.05*math.sin(f*.35)*w-.25*(1-ss(f,114,137)),.40+.05*math.cos(f*.35)*w+.35*(1-ss(f,114,137)),.18); sq=1-.05*w*(1+math.sin(f*.8))/2; b.scale=(sq,1/sq**.5,1)
    k=min(max((f-P0)/(P1-P0),0),1); ts,tt=O['sauce tube'],O['sauce stream']
    if k>0:
        n=max(6,int(k*len(SP))); Pn=SP[:n]; an=np.linspace(0,1,len(SP))[:n]; R=.062+.008*np.sin(an*190)+.006*np.sin(an*77+1); fresh=np.arange(n)[::-1]; R=R*(1-.35*np.exp(-fresh/6.)); setmesh(ts,*(lambda q:tube(*q))(capped(Pn,R)))
        ts.parent=None; ts.location=O['slice2'].location-rest('slice2')[0]; ts.rotation_euler=(O['slice2'].rotation_euler.x,0,O['slice2'].rotation_euler.z-rest('slice2')[1][2])
    else: setmesh(ts,np.zeros((0,3)),np.zeros((0,4),int))
    if P0-2<=f<=P1+2:
        e=SP[int(k*(len(SP)-1))]; top=np.array(tp); m=np.linspace(0,1,24)[:,None]; q=top*(1-m)+e*m; R=np.linspace(.030,.050,24)*(1-ss(f,P1,P1+3)*.6); setmesh(tt,*tube(q,R))
    else: setmesh(tt,np.zeros((0,3)),np.zeros((0,4),int))
    loose(f); sparks(f); cheese(f)
    # type standing in the scene
    def word(n,on,z,w): 
        o=O[n]; o.hide_render=on<=.002; o['glow']=on*.72; o.scale=(1,1,1); s=w/WID[n]; o.scale=(s,s,s); o.location=(0,3.1,z)
    br='w_brand_p' if TALL else 'w_brand'; O['w_brand' if TALL else 'w_brand_p'].hide_render=True
    lit=.30+.70*ss(f,60,100); word(br,lit*(1-ss(f,109,125)),(3.12 if TALL else 1.44)+(1-ss(f,40,104))*(.35),3.35 if TALL else 7.35)
    word('w_sauce',ss(f,127,145)*(1-ss(f,172,188))*.8,2.35 if TALL else .72,3.3 if TALL else 5.9); word('w_pour',ss(f,300,326)*(1-ss(f,362,382))*.8,2.75 if TALL else 1.05,3.35 if TALL else 6.75)
    for n in('w_brand','w_brand_p','w_sauce','w_pour'): O[n].data.update_tag(); O[n].update_tag()
    # camera
    K=[(0,18.4,2.06,3.5,0),(48,18.0,2.05,3.5,0),(100,12.3,1.36,5,0),(108,12.2,1.36,5,0),(140,12.6,1.52,15.5,-9),(172,12.4,1.50,15.5,-4),(216,17.6,2.06,5,7),(262,17.0,2.06,4,12),(300,12.9,1.42,6,5),(340,11.9,1.28,8,1),(LAST,12.2,1.20,8,0)]
    if TALL: K=[(0,15.2,2.0,3.5,0),(48,14.9,2.0,3.5,0),(100,12.6,1.75,5,0),(108,12.5,1.75,5,0),(140,13.0,1.72,15.5,-9),(172,12.8,1.7,15.5,-4),(216,18.8,2.05,5,7),(262,18.5,2.05,4,12),(300,13.0,1.75,6,5),(340,12.4,1.65,8,1),(LAST,12.5,1.30,8,0)]
    xs=[k[0] for k in K]; i=max(0,min(len(K)-2,sum(x<=f for x in xs)-1)); v=[]
    for c in range(1,5):   # monotone cubic between the stations
        y=[k[c] for k in K]; dl=[(y[j+1]-y[j])/(xs[j+1]-xs[j]) for j in range(len(K)-1)]; m=[0]+[0 if dl[j-1]*dl[j]<=0 else 2*dl[j-1]*dl[j]/(dl[j-1]+dl[j]) for j in range(1,len(dl))]+[0]
        H=xs[i+1]-xs[i]; t=min(max((f-xs[i])/H,0),1); v.append((2*t**3-3*t*t+1)*y[i]+(t**3-2*t*t+t)*H*m[i]+(-2*t**3+3*t*t)*y[i+1]+(t**3-t*t)*H*m[i+1])
    cam(*v)
def cam(d,z,el,az):
    el,az=math.radians(el),math.radians(az); t=Vector((0,0,z)); p=t+Vector((math.sin(az)*math.cos(el),-math.cos(az)*math.cos(el),math.sin(el)))*d; p.z=max(p.z,.12); C.location=p; C.rotation_euler=(t-p).to_track_quat('-Z','Y').to_euler(); C.data.dof.focus_distance=(p-Vector((0,0,min(z,1.2)))).length-.85
cd=bpy.data.cameras.new('cam'); C=O.new('cam',cd); S.collection.objects.link(C); S.camera=C; cd.dof.use_dof=True; cd.dof.aperture_fstop=.62; cd.dof.aperture_blades=0; cd.clip_end=200
cd.sensor_fit='HORIZONTAL'; cd.lens=70 if not TALL else 118; 
if TALL: cd.sensor_width=36
S.render.resolution_x,S.render.resolution_y=(1080,1920) if TALL else (1920,1080); S.render.resolution_percentage=a.scale
# ---- low key light
def area(n,loc,tgt,size,power,col,sy=None):
    l=bpy.data.lights.new(n,'AREA'); l.energy=power; l.color=col; l.size=size
    if sy: l.shape='RECTANGLE'; l.size_y=sy
    o=O.new(n,l); S.collection.objects.link(o); o.location=loc; o.rotation_euler=(Vector(tgt)-Vector(loc)).to_track_quat('-Z','Y').to_euler(); o.visible_camera=False; return o
area('key',(-5.2,-3.4,6.6),(0,0,1.0),2.4,1050,(1,.82,.62)); area('rim',(5.0,4.4,3.6),(0,0,1.2),1.6,760,(1,.42,.14),3.4); area('rim2',(-4.6,4.6,2.6),(0,0,1.2),1.0,330,(1,.62,.34),3.0)
area('fill',(3.6,-7.5,1.6),(0,0,1.1),3.5,120,(1,.74,.54)); area('glow',(0,9.0,5.5),(0,14,2.2),5.0,190,(1,.30,.07))
w=bpy.data.worlds.new('w'); S.world=w; w.use_nodes=True; nt=w.node_tree; bg=nt.nodes['Background']; en=nt.nodes.new('ShaderNodeTexEnvironment'); en.image=bpy.data.images.load(os.path.join(HERE,'tex/studio.hdr')); nt.links.new(en.outputs[0],bg.inputs[0]); bg.inputs[1].default_value=.026
S.render.engine='CYCLES'; cy=S.cycles; cy.samples=a.samples; cy.use_adaptive_sampling=True; cy.adaptive_threshold=.035; cy.use_denoising=True; cy.denoiser='OPENIMAGEDENOISE'; cy.max_bounces=8; cy.transmission_bounces=6; cy.caustics_reflective=False; cy.caustics_refractive=False; cy.sample_clamp_indirect=6
S.render.use_persistent_data=True
if a.gpu:
    P=bpy.context.preferences.addons['cycles'].preferences; P.compute_device_type='OPTIX'; P.get_devices(); [setattr(d,'use',d.type=='OPTIX') for d in P.devices]; cy.device='GPU'; cy.denoising_use_gpu=True
S.view_settings.view_transform='Khronos PBR Neutral'; S.view_settings.exposure=.05
S.render.image_settings.file_format='PNG'; S.render.image_settings.color_mode='RGB'
WID={}
# the words fade as they cool, so they never stand there as grey letters
nt=bpy.data.materials['ember type'].node_tree; L=nt.links.new; b=nt.nodes['Principled BSDF']; g_=next(n for n in nt.nodes if n.type=='ATTRIBUTE'); mr=nt.nodes.new('ShaderNodeMapRange'); mr.inputs['From Max'].default_value=.24; mr.interpolation_type='SMOOTHSTEP'; L(g_.outputs['Fac'],mr.inputs[0]); L(mr.outputs[0],b.inputs['Alpha'])
for n in('w_brand','w_brand_p','w_sauce','w_pour'): WID[n]=O[n].dimensions.x or (bpy.context.view_layer.update() or O[n].dimensions.x)
if __name__=='__main__' and a.mode in('film','env'):
    if a.mode=='env':
        pose(250+0); 
        for n in list(REST)+['ring0']+[f'pickle{i}' for i in range(4)]: p,r=rest(n); O[n].location=p; O[n].rotation_euler=r
        bpy.context.view_layer.update(); dg=bpy.context.evaluated_depsgraph_get(); V=[]
        for n in list(REST)+['ring0']+[f'pickle{i}' for i in range(4)]:
            e=O[n].evaluated_get(dg); m=e.to_mesh(); c=np.empty(len(m.vertices)*3,np.float32); m.vertices.foreach_get('co',c); c=c.reshape(-1,3); M=np.array(e.matrix_world); V.append(c@M[:3,:3].T+M[:3,3]); e.to_mesh_clear()
        np.save(os.path.join(HERE,'env.npy'),np.vstack(V).astype(np.float32)); print('ENV',sum(map(len,V)))
    else:
        fs=[int(x) for x in a.frames.split(',')] if '-' not in a.frames else list(range(int(a.frames.split('-')[0]),int(a.frames.split('-')[1])+1,a.step)); i,n=map(int,a.shard.split('/'))
        for f in fs[i::n]:
            fp=os.path.join(a.out,f'{f:04d}.png')
            if os.path.exists(fp) and a.scale==100: continue
            pose(f); S.render.filepath=fp; bpy.ops.render.render(write_still=True); print('FRAME',f,flush=True)
