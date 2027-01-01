# Packs rendered frames into the single-file page.  python3 src/pack.py <frames root> <out.html>
# frames root holds wide/0000.png.., tall/0000.png.. (every 2nd), and {clean,cut,lineup}_{wide,tall}.png + anchors_*.json
import sys,os,json,base64,glob,io
from PIL import Image
from concurrent.futures import ThreadPoolExecutor as T
R,OUT=sys.argv[1:3]; H=os.path.dirname(os.path.abspath(__file__)); Q=dict(wide=76,tall=74); SZ=dict(wide=(1920,1080),tall=(900,1600))
# gentle print curve: deeper blacks, a little more snap
LUT=[max(0,min(255,round(255*((x/255)**1.10*(1.10-.10*(x/255)**1.10*1.0)-.012)))) for x in range(256)]
def enc(p,q,sz):
    im=Image.open(p); im=im.convert('RGBA' if 'cut' in os.path.basename(p) else 'RGB'); 
    im=im.point(LUT*3+(list(range(256)) if im.mode=='RGBA' else []))
    if im.size!=sz: im=im.resize(sz,Image.LANCZOS)
    b=io.BytesIO(); im.save(b,'WEBP',quality=q,method=5); return b.getvalue()
meta={};data=[]
for k,step in(('wide',1),('tall',2)):
    fs=sorted(glob.glob(f'{R}/{k}/[0-9]*.*')); 
    if not fs: continue
    with T(8) as ex: bl=list(ex.map(lambda p:enc(p,Q[k],SZ[k]),fs)); pl=list(ex.map(lambda n:enc(glob.glob(f'{R}/{n}_{k}.*')[0],88,SZ[k]),('clean','cut','empty','lineup')))
    an=json.load(open(f'{R}/anchors_{k}.json')); fr=[];ch=[b'']
    for b in bl:
        if len(ch[-1])>1_200_000: ch.append(b'')
        fr.append([len(ch)-1,len(ch[-1]),len(b)]); ch[-1]+=b
    ch.append(b''); pm={}
    for n,b in zip(('clean','cut','empty','lineup'),pl): pm[n]=[len(ch)-1,len(ch[-1]),len(b)]; ch[-1]+=b
    meta[k]=dict(w=SZ[k][0],h=SZ[k][1],step=step,frames=fr,plates=pm,hero=an['hero'],line=an['line'],labels={int(a):v for a,v in an['labels'].items()})
    data+=[(k,i,c) for i,c in enumerate(ch)]; print(k,len(fs),'frames',round(sum(map(len,ch))/1e6,1),'MB')
h=open(f'{H}/page.html').read(); W=os.path.join(os.path.dirname(H),'web'); f=lambda n:base64.b64encode(open(f'{W}/{n}.woff2','rb').read()).decode()
if not os.path.isdir(W): W=H
h=h.replace('/*FONTS*/',''.join(f"@font-face{{font-family:{a};font-weight:{w};font-display:swap;src:url(data:font/woff2;base64,{f(n)}) format('woff2')}}\n" for a,w,n in(('Anton',400,'Anton'),('Barlow',500,'Barlow'),('Barlow',600,'Barlow600'))))
h=h.replace('/*META*/null',json.dumps(meta,separators=(',',':'))).replace('<!--DATA-->',''.join(f'<script type="text/plain" id="{k}{i}">{base64.b64encode(c).decode()}</script>\n' for k,i,c in data)+'<script>film.pump()</script>')
open(OUT,'w').write(h); print(OUT,round(os.path.getsize(OUT)/1e6,1),'MB')
