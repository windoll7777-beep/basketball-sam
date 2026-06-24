import glob, os
from PIL import Image, ImageDraw

FRAMES = sorted(f for f in glob.glob("/tmp/kali_out/*.jpg") if "GRID" not in os.path.basename(f))
OUT = "/tmp/kali_out/CONTACT_RED.jpg"

cols = 5
tw, th = 384, 216
n = len(FRAMES)
rows = (n + cols - 1) // cols
g = Image.new("RGB", (cols*tw + (cols+1)*6, rows*(th+18) + (rows+1)*6), (16,16,16))
d = ImageDraw.Draw(g)
for i, f in enumerate(FRAMES):
    tag = os.path.basename(f).replace(".jpg","")
    im = Image.open(f).convert("RGB")
    im.thumbnail((tw, th))
    c, r = i % cols, i // cols
    x = 6 + c*(tw+6)
    y = 6 + r*(th+18+6)
    d.text((x+3, y+1), tag.replace("_t"," t"), fill=(255,255,0))
    g.paste(im, (x, y+18))
g.save(OUT, quality=82)
print(f"DONE {n} frames -> {OUT}")
