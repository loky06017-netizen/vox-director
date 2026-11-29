import hashlib,json
import numpy as np
from pathlib import Path

from PIL import Image,ImageDraw
from collage_motion import Context,Pose
from collage_motion.core import Cue,Camera,paint

root=Path('out/refinement/verification')
source=Image.open('artifacts/collage-motion-v2/scenes/assets/field.png').convert('RGBA')
source.thumbnail((141,164),Image.Resampling.LANCZOS)
d=ImageDraw.Draw(source)
for x in range(13,source.width,17):
    d.line((x,10,x,source.height-12),fill="#d06748",width=1)
for y in range(13,source.height,17):
    d.line((11,y,source.width-12,y),fill="#5babb4",width=1)
source.save(root/'paper-photo-grid.png')
ctx=Context({},684,refined=True)
names=['paper_unfold','paper_fold','paper_roll','paper_curl','page_turn','paper_tear','paper_crumple']
sheet=Image.new("RGB",(4*255,7*250),"#dbc7ab")
labels=ImageDraw.Draw(sheet)
tested={}
for row,name in enumerate(names):
    args={"direction":"right"} if name!="paper_crumple" else {"intensity":.97,"grid":7}
    if name=="paper_curl":
        args.update(corner="bottom-right",intensity=205)
    raw={"effect":name,"start":0,"duration":128/30,"ease":"linear","params":args}
    f=Cue.parse(raw,'layer',refined=True)
    b=Cue.parse(dict(raw,reverse=True),'layer',refined=True)
    sign=[]
    mismatches=[]
    for i in range(129):
        pose=Pose(source,128,114,scale=.91)
        a=f.apply(pose,i/30,ctx)
        r=b.apply(pose,(128-i)/30,ctx)
        assert a.opacity==r.opacity,(name,i)
        if a.image.size!=r.image.size or a.image.tobytes()!=r.image.tobytes():
            first=Image.new("RGBA",(270,240),"#e7d5b5")
            second=first.copy()
            paint(first,a,Camera(),1)
            paint(second,r,Camera(),1)
            delta=np.abs(np.asarray(first,dtype=np.int16)-np.asarray(second,dtype=np.int16))
            mismatches.append((i,float(delta.mean()),int((delta.max(axis=-1)>5).sum())))
        sign.append(hashlib.sha256(a.image.tobytes()).hexdigest())
        if i in (0,41,74,128):
            col=(0,41,74,128).index(i)
            tile=Image.new("RGBA",(255,228),"#e7d5b5")
            if a.opacity>0:
                paint(tile,a,Camera(),1)
            sheet.paste(tile.convert('RGB'),(255*col,250*row))
            labels.text((255*col+10,250*row+230),f"{name}  {i}/128",fill="#312c24")
    tested[name]={"frames_at_30_fps":129,"exact_rasters":129-len(mismatches),
                  "floating_point_differences":mismatches,"distinct_geometry_and_color":len(set(sign))}
sheet.save(root/'paper-mesh-control.jpg',quality=90)
(root/'paper-grid-control.json').write_text(json.dumps(tested,indent=2)+"\n")
print("7 paper effects × 129 frames in the grid check")
