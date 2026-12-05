import sys, json, subprocess, numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, '/home/claude/ol'); import fx3
k, cx, hook, sub, snd, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6]
FPS, DUR, CW = 24, 20, 608
F = '/usr/share/fonts/truetype/google-fonts/Poppins-'
def overlay():
    im = Image.new('RGBA', (1080, 1920), (0, 0, 0, 0)); a = np.zeros((1920, 1080), np.float32)
    a[:420] = np.linspace(0.55, 0, 420)[:, None]; a[-420:] = np.linspace(0, 0.6, 420)[:, None]
    g = Image.fromarray((a * 255).astype(np.uint8)); im.putalpha(g)
    d = ImageDraw.Draw(im)
    def txt(y, s, size, style, col):
        f = ImageFont.truetype(F + style + '.ttf', size); w = d.textlength(s, font=f)
        sh = Image.new('RGBA', im.size, (0, 0, 0, 0)); ImageDraw.Draw(sh).text(((1080 - w) / 2 + 3, y + 4), s, font=f, fill=(0, 0, 0, 200))
        im.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6))); d.text(((1080 - w) / 2, y), s, font=f, fill=col)
    txt(240, hook, 68, 'BoldItalic', (255, 236, 200, 255))
    if sub: txt(335, sub, 44, 'MediumItalic', (255, 255, 255, 255))
    txt(1560, 'Full 1-hour version on YouTube', 46, 'BoldItalic', (255, 236, 200, 255))
    txt(1630, '@OutbackLullabySleep', 38, 'MediumItalic', (255, 255, 255, 255))
    o = np.asarray(im).astype(np.float32) / 255; return o[..., :3], o[..., 3:]
ov, oa = overlay()
a = fx3.FX(f'v567/{k}.png', json.load(open(f'cfg5/{k}.json')))
p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1080x1920', '-r', str(FPS), '-i', '-',
    '-ss', '30', '-t', str(DUR), '-i', snd, '-af', f'afade=in:d=1,afade=out:st={DUR-1.5}:d=1.5', '-c:v', 'libx264', '-crf', '20', '-preset', 'veryfast',
    '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k', '-shortest', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
for i in range(FPS * DUR):
    t = i / (FPS * DUR); x = int(np.clip(cx - CW / 2 + 160 * (0.5 - 0.5 * np.cos(np.pi * t)) - 80, 0, 1920 - CW))
    fr = a.frame(i)[:, x:x + CW]
    fr = cv2.resize(fr, (1080, 1920), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    fr = fr * (1 - oa) + ov * oa
    if i < 12: fr *= i / 12
    p.stdin.write((np.clip(fr, 0, 1) * 255).astype(np.uint8).tobytes())
p.stdin.close(); sys.exit(p.wait())
