import hashlib,json,sys
from pathlib import Path
from collage_motion import Timeline
from examples.collage_motion.verify_v2 import APPROVED_SHOTS

src=Path(sys.argv[1]).resolve()
data=json.loads(src.read_text(encoding="utf-8"))
data["shots"]=[data["shots"][n-1] for n in APPROVED_SHOTS]
clock=Timeline(data,src.parent)
output=Path(sys.argv[2])
cursor=0
answers={}
for shot in clock.shots:
    name=data["shots"][len(answers)].get("name") or f"shot-{len(answers)+1}"
    records=[hashlib.sha256(clock.frame(cursor+i).tobytes()).hexdigest() for i in range(shot.frames)]
    answers[name]=records
    cursor+=shot.frames
    print(name,shot.frames,flush=True)
output.write_text(json.dumps(answers,indent=2)+"\n")
