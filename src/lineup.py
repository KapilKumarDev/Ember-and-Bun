# The hand-over at the end: clean plate, cut-out hero, the six-plinth line-up, and every on-screen anchor the page needs.
#   blender -b film.blend -P src/lineup.py -- --cfg wide --mode clean|cut|lineup|anchors --out DIR
import os,sys
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'film.py')).read(),'film.py','exec'))
from bpy_extras.object_utils import world_to_camera_view as W2C
HERO=list(REST)+['ring0','cheese skin','cheese stream','sauce tube']+[f'pickle{i}' for i in range(4)]
def px(p): bpy.context.view_layer.update(); q=W2C(S,C,Vector(p)); return [round(q.x,5),round(1-q.y,5)]
def fam(n): return [O[n]]+list(O[n].children)
POS=[(-3.2,1.5,.30),(3.2,1.5,.30),(-5.85,3.9,1.0),(5.85,3.9,1.0),(0,5.0,1.95)] if not TALL else [(-1.72,2.4,1.55),(1.72,2.4,1.55),(-1.72,4.6,3.85),(1.72,4.6,3.85),(0,6.4,5.75)]
def camline():
    if TALL: cam(23.4,2.55,8,0)
    else: cam(29.2,1.30,8,0)
    C.data.dof.focus_distance=(C.location-Vector((0,0,.8))).length-.8; cd.dof.aperture_fstop=.34
def outp(n): S.render.filepath=os.path.join(a.out,f'{n}_{a.cfg}.png'); bpy.ops.render.render(write_still=True); print('FRAME',n)
pose(LAST)
if a.mode in('clean','cut'):
    if a.mode=='clean':
        for n in HERO:
            for o in fam(n): o.visible_camera=False
        outp('clean')
    else:
        keep={o.name for n in HERO for o in fam(n)}
        for o in O:
            if o.type in('MESH','FONT') and o.name not in keep: o.visible_camera=False
        S.render.film_transparent=True; S.render.image_settings.color_mode='RGBA'; outp('cut')
if a.mode=='lineup':
    for n in HERO:
        for o in fam(n): o.visible_camera=False
    for i in range(46): O[f'spark{i}'].hide_render=True
    O['board'].hide_render=True; O['floor'].location.z=-1.15 if not TALL else -1.6; O['wall'].location=(0,3,-2)
    def dup(n,p,r,s=1,mat=None):
        o=O[n]; c=o.copy(); 
        if mat: c.data=o.data.copy(); c.data.materials[0]=mat
        S.collection.objects.link(c); c.location=p; c.rotation_euler=r; c.scale=(s,s,s); c.hide_render=False; c.visible_camera=True
        for k in o.children: d=k.copy(); S.collection.objects.link(d); d.parent=c; d.visible_camera=True
        return c
    ch=bpy.data.materials['charcoal bun']; H=dict(heel=.375,leaf1=.10,leaf2=.10,patty1=.225,patty2=.225,slice1=.05,slice2=.05,ring=.215,tomato=.085,pickle=.05)
    def burger(pos,items,yaw,bun=None):
        z=0; b=Vector(pos)
        for k,it in enumerate(items):
            key=it.rstrip('0123456789') if it[:4] in('ring','toma','pick') else it; r=(0,0,yaw+k*.9)
            if key=='tomato':
                for j in range(3): t=j*2.09+yaw; dup(f'tomato{j}',b+Vector((.5*math.cos(t),.5*math.sin(t),z+.015*j)),(.03,-.03,t))
            elif key=='pickle':
                for j in range(5): t=j*1.257+yaw; dup(f'pickle{j}',b+Vector((.70*math.cos(t),.70*math.sin(t),z+.01*j)),(.05,.04,t))
            elif key=='ring': dup(it,b+Vector((.03*k%.1,0,z+.10)),(.03,.02,yaw+k),1.45)
            elif it in('crown','heel'): dup(it,b+Vector((0,0,z)),(0.03*(it=='crown'),-.03*(it=='crown'),yaw),1,bun)
            else: dup(it,b+Vector((0,0,z)),r)
            z+=H.get(key,0)
    burger(POS[0],['heel','leaf1','tomato','patty1','slice1','crown'],.3)
    burger(POS[1],['heel','patty2','slice2','ring1','ring2','crown'],1.1)
    burger(POS[2],['heel','leaf2','patty1','slice2','pickle','crown'],2.0,ch)
    burger(POS[3],['heel','leaf1','tomato','leaf2','pickle','patty2','crown'],.8)
    burger(POS[4],['heel','patty1','slice1','patty2','slice2','patty1','slice1','crown'],-.4)
    fl=O['floor'].location.z-.16
    for (x,y,z) in [(0,0,0)]+POS:
        h=z-fl; rr=1.72 if not TALL else 1.5; bpy.ops.mesh.primitive_cylinder_add(vertices=160,radius=rr,depth=h,location=(x,y,z-h/2)); p=bpy.context.object; p.data.materials.append(O['board'].data.materials[0]); bv=p.modifiers.new('b','BEVEL'); bv.width=.035; bv.segments=4; bv.limit_method='ANGLE'; bpy.ops.object.shade_auto_smooth()
    for (x,y,z),pw in zip(POS,(1,1,.85,.7,.45)):
        area('k',(x-3.4,y-3.2,z+5.2),(x,y,z+1),1.8,135*pw,(1,.80,.58)); area('r',(x+2.6,y+3.0,z+2.8),(x,y,z+1.2),1.0,80*pw,(1,.42,.14),2.2)
    camline(); outp('lineup')
    for n in HERO:
        for o in fam(n): o.hide_render=True
    outp('empty')
if a.mode=='anchors':
    R={'hero':dict(base=px((0,0,0)),x=px((1,0,0))),'labels':{}}
    T=[('crown',(1.0,-.35,.36),(-1.0,-.35,.36)),('ring0',(.72,-.30,.02),(-.72,-.30,.02)),('patty2',(1.06,-.30,.10),(-1.06,-.30,.10)),('leaf1',(1.06,-.36,.02),(-1.06,-.36,.02))]
    for f in range(196,300):
        pose(f); bpy.context.view_layer.update(); R['labels'][f]=[[px(O[n].location+Vector(q)) for q in (r,l)] for n,r,l in T]
    camline(); R['line']=dict(base=px((0,0,0)),x=px((1,0,0)),names=[px((x,y-1.75,z-.24)) for x,y,z in POS],hero=px((0,-1.75,-.24))); json.dump(R,open(os.path.join(a.out,f'anchors_{a.cfg}.json'),'w')); print('FRAME anchors')
