import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
import numpy as np
from PIL import Image, ImageChops
from collage_motion import Camera, Context, Pose, load_scene
from collage_motion.core import paint
from collage_motion.geometry import project
from collage_motion.marks import hatch_paths, path_matte
from collage_motion.morph import match_contours
from collage_motion.reveal import halftone_reveal,wipe
from collage_motion.surface import crumple_mesh

def diff(a,b):
    return sum(ImageChops.difference(a,b).getdata())

art=Image.new("RGBA",(300,200),"white")
pose=Pose(art,195,195)
ctx=Context({},684)
rr={}
rr["D10"]={
    "step_9_step_31_same":halftone_reveal(pose,.4,{"step":9},ctx).image.tobytes()==halftone_reveal(pose,.4,{"step":31},ctx).image.tobytes(),
    "down_right_same":wipe(art,.44,{"direction":"down"}).tobytes()==wipe(art,.44,{"direction":"right"}).tobytes(),
    "seed_same":wipe(art,.44,{"seed":2}).tobytes()==wipe(art,.44,{"seed":18}).tobytes(),
}
tile=Image.new("RGBA",(24,24),"red")
initial=Image.new("RGBA",(64,64))
changed=initial.copy()
paint(initial,Pose(tile,32,32),Camera(),1)
paint(changed,Pose(tile,32.38,32),Camera(),1)
rr["D08"]={"fractional_pan_same":initial.tobytes()==changed.tobytes(),"movement_px":.38}
scene=load_scene("artifacts/collage-motion-v2/scenes/full-showreel-v2.json")
r=next(q for l in scene.shots[8].composition.layers for q in l.cues)
layer=next(l for l in scene.shots[8].composition.layers if l.cues)
sample=r.effect.function(layer.base,1,r.options,scene.context)
vector=scene.context.vectors[r.options["svg"]]
fit=path_matte(sample.image.size,vector)
masked=ImageChops.subtract(sample.image.getchannel("A"),fit)
rr["D02"]={"photo_hatch_opaque_outside_at_threshold_24":sum(a>24 for a in masked.getdata())}
for i in (6,10,14,15,16,17,18,20,21,22):
    shot=scene.shots[i]
    key=next((l for l in shot.composition.layers if l.cues),None)
    if key:
        a=key.evaluate(1.5,scene.context)
        b=key.evaluate(3.2,scene.context)
        rr[f"shot_{i+1}"]={"alpha_bbox_1_5":a.image.getbbox(),"alpha_bbox_3_2":b.image.getbbox(),"same_image":a.image.tobytes()==b.image.tobytes()}

mesh_status={}
for width,height in [(710,840),(500,260)]:
    for cells in [4,7,9]:
        signs=[]
        for progress in np.linspace(0,1,127):
            uv,mesh=crumple_mesh(width,height,cells,progress,728)
            points=np.asarray([project(v,2.8*max(width,height)) for v in mesh.reshape(-1,3)]).reshape(cells+1,cells+1,2)
            for y,x in np.ndindex(cells,cells):
                a,b,c,d=points[y,x],points[y,x+1],points[y+1,x+1],points[y+1,x]
                l,m=(b-a,c-a) if (x+y)%2==0 else (b-a,d-a)
                signs.append(l[0]*m[1]-l[1]*m[0])
            mesh_status[f"{width}x{height}/{cells}"]={"negative_samples":int(sum(n<=0 for n in signs)),"min_signed_area":round(float(min(signs)),2)}
rr["D06"]=mesh_status
Path("out/refinement/g0/diagnostics.json").write_text(json.dumps(rr,indent=2)+"\n")
print(rr["D02"],rr["D10"],rr["D08"],rr["D06"])
