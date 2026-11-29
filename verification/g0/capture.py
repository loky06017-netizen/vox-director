import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

assets=Path("artifacts/collage-motion-v2")
root=Path("out/refinement/g0")
movies={
    "show": "collage-motion-full-showreel-v2",
    "compare": "collage-motion-before-after",
    "madeira": "madeira-cinematic-test",
}
segments={
    "D01-rig":("show",63.0,4.2),
    "D02-draw":("show",33.6,4.2),
    "D03-brush":("show",42.,4.2),
    "D04-stop":("show",71.4,4.2),
    "D05-morph":("show",67.2,4.2),
    "D06-crumple":("show",25.2,4.2),
    "D07-assembly":("show",58.8,4.2),
    "D08-parallax":("show",84.,4.2),
    "D09-match":("show",92.4,4.2),
    "D10-wipe":("madeira",14.,4.),
    "D11-type":("show",75.6,4.2),
    "D12-action":("madeira",8.,6.6),
    "D13-combine":("madeira",5.,4.2),
}
(root/"before-fixtures.json").write_text(json.dumps(segments,indent=2)+"\n")
font=ImageFont.truetype("DejaVuSans.ttf",15)
clip_dir=root/"baseline-clips"
clip_dir.mkdir(exist_ok=True)
decode={}
for label,movie in movies.items():
    data=subprocess.check_output([
        "ffmpeg","-v","error","-threads","1","-i",str(assets/"videos"/(movie+".mp4")),
        "-vf","fps=2,scale=180:320","-pix_fmt","rgb24","-threads","1","-f","rawvideo","-",
    ])
    decode[label]=data
    count=len(data)//(180*320*3)
    details=root/"proof"
    details.mkdir(exist_ok=True)
    for offset in range(0,count,50):
        frames=range(offset,min(offset+50,count))
        sheet=Image.new("RGB",(10*180,((len(frames)+9)//10)*344),"#171d29")
        draw=ImageDraw.Draw(sheet)
        for i,j in enumerate(frames):
            b=180*320*3
            x,y=i%10*180,i//10*344
            sheet.paste(Image.frombytes("RGB",(180,320),data[j*b:(j+1)*b]),(x,y))
            draw.text((x+7,y+322),f"{j/2:0.1f}s",font=font,fill="#fffffa")
        sheet.save(details/f"{label}-{offset:03d}.jpg",quality=88)
for name,(label,start,duration) in segments.items():
    subprocess.run([
        "ffmpeg","-nostdin","-v","error","-y","-threads","1","-ss",str(start),
        "-i",str(assets/"videos"/(movies[label]+".mp4")),"-t",str(duration),
        "-an","-c:v","libx264","-preset","ultrafast","-crf","18","-threads","1",
        str(clip_dir/(name+".mp4")),
    ],check=True)
