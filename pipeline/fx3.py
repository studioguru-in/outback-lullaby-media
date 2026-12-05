"""V5-V7 effects on top of RainAnim: twinkling fairy/string lights, hammock swing, surf slide,
drifting mist, moon-path shimmer. All periodic over the 60 s loop (seamless)."""
import sys, json, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/claude/ol')
import animate2 as A, rain_fx as R
W, H, FPS, LOOP, TAU = A.W, A.H, A.FPS, A.LOOP, A.TAU
per = A.per

class FX(R.RainAnim):
    def __init__(self, path, cfg):
        super().__init__(path, cfg)
        rng = np.random.default_rng(13)
        base = cv2.resize(cv2.imread(path)[..., ::-1], (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        luma = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
        YY, XX = np.mgrid[0:H, 0:W].astype(np.float32); self.XX, self.YY = XX, YY
        # twinkling lights: bright small blobs inside boxes, 6 phase groups
        self.tw = []
        for x0, y0, x1, y1 in cfg.get("twinkle", []):
            th = cv2.morphologyEx(luma, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            m = np.zeros_like(luma); m[y0:y1, x0:x1] = 1
            blob = cv2.dilate(np.clip((th - 0.08) * 5, 0, 1) * m, None, iterations=2)
            grp = (cv2.resize(rng.random((H // 10 + 1, W // 10 + 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) * 6).astype(int)
            for g in range(6):
                self.tw.append((cv2.GaussianBlur(blob * (grp == g), (0, 0), 4)[..., None], int(rng.integers(3, 9)), rng.random() * TAU))
        # displacement regions (post-crop)
        self.swing = cfg.get("swing", [])   # [x0,y0,x1,y1,amp_px,anchor_y,k]
        self.surf = cfg.get("surf", [])     # [x0,y0,x1,y1,amp_px,k]
        self.dmasks = []
        for s in self.swing + self.surf:
            m = np.zeros((H, W), np.float32); m[s[1]:s[3], s[0]:s[2]] = 1
            self.dmasks.append(cv2.GaussianBlur(m, (0, 0), 25))
        # mist
        self.mist = []
        for x0, y0, x1, y1, al in cfg.get("mist", []):
            h, w = y1 - y0, x1 - x0
            n1 = A.tile_noise(h, w, w / 3, rng, 3); n2 = A.tile_noise(h, w, w / 6, rng, 3)
            fade = np.ones((h, w), np.float32); e = 60
            fade[:e] *= np.linspace(0, 1, e)[:, None]; fade[-e:] *= np.linspace(1, 0, e)[:, None]
            fade[:, :e] *= np.linspace(0, 1, e)[None]; fade[:, -e:] *= np.linspace(1, 0, e)[None]
            self.mist.append((x0, y0, x1, y1, al, n1, n2, fade))
        # scrolling window landscape (train moving): mirrored tile, k passes per loop
        self.scroll = []
        for x0, y0, x1, y1, k in cfg.get("scroll", []):
            reg = base[y0:y1, x0:x1]; tile = np.concatenate([reg, reg[:, ::-1]], 1)
            m = np.ones((y1 - y0, x1 - x0), np.float32); e = 40; m[:e] *= np.linspace(0, 1, e)[:, None]; m[-e:] *= np.linspace(1, 0, e)[:, None]; m[:, :25] *= np.linspace(0, 1, 25)[None]; m[:, -25:] *= np.linspace(1, 0, 25)[None]
            self.scroll.append((x0, y0, x1, y1, k, tile, m[..., None]))
        self.bob = cfg.get("bob")
        # moon path shimmer: brighten bright pixels in box with moving noise
        self.shim = []
        for x0, y0, x1, y1 in cfg.get("shimmer", []):
            h, w = y1 - y0, x1 - x0
            b = np.clip((luma[y0:y1, x0:x1] - 0.35) * 3, 0, 1)
            self.shim.append((x0, y0, x1, y1, b[..., None], A.tile_noise(h * 2, w, 12, rng, 2)))

    def frame(self, i):
        img = super().frame(i).astype(np.float32) / 255
        t = i / FPS
        if self.dmasks:
            mx = self.XX.copy(); my = self.YY.copy(); j = 0
            for x0, y0, x1, y1, amp, ay, k in self.swing:
                d = np.clip((self.YY - ay) / max(1, y1 - ay), 0, 1)
                mx -= self.dmasks[j] * d * amp * per(t, k); j += 1
            for x0, y0, x1, y1, amp, k in self.surf:
                ph = per(t, k); d = np.clip((self.YY - y0) / max(1, y1 - y0), 0, 1)
                my += self.dmasks[j] * amp * ph * np.sin(np.pi * d)
                mx += self.dmasks[j] * 1.5 * np.sin(self.YY * 0.08 - TAU * k * 2 * t / LOOP); j += 1
            img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for x0, y0, x1, y1, k, tile, m in self.scroll:
            w2 = tile.shape[1]; off = int(t / LOOP * k * w2) % w2
            r = np.roll(tile, -off, axis=1)[:, :x1 - x0]
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - m) + r * m
        if self.bob:
            amp, k = self.bob; dy = amp * (0.6 * per(t, k) + 0.4 * per(t, k * 2.5 if False else k * 2, 1))
            M = np.float32([[1, 0, 0], [0, 1, dy]]); img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        for m, k, ph in self.tw:
            img += m * 0.55 * np.sin(TAU * k * t / LOOP + ph) * np.array([1.0, 0.8, 0.45], np.float32)
        for x0, y0, x1, y1, al, n1, n2, fade in self.mist:
            w = x1 - x0
            a = np.roll(n1, int(t / LOOP * w), axis=1); b = np.roll(n2, -int(2 * t / LOOP * w), axis=1)
            m = (np.clip((a - 0.4) * 1.8, 0, 1) * 0.6 + np.clip((b - 0.45) * 1.8, 0, 1) * 0.4) * fade * al
            reg = img[y0:y1, x0:x1]
            img[y0:y1, x0:x1] = reg * (1 - m[..., None]) + m[..., None] * np.array([0.78, 0.82, 0.82], np.float32)
        for x0, y0, x1, y1, b, n in self.shim:
            h = y1 - y0; off = int(t / LOOP * h * 2 * 8) % (h * 2)
            s = np.roll(n, off, axis=0)[:h][..., None]
            img[y0:y1, x0:x1] *= 1 + b * (s - 0.5) * 0.9
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)

if __name__ == "__main__":
    if sys.argv[1] == "still":
        a = FX(sys.argv[2], json.load(open(sys.argv[3])))
        cv2.imwrite(sys.argv[5], a.frame(int(float(sys.argv[4]) * FPS))[..., ::-1]); sys.exit()
    a = FX(sys.argv[1], json.load(open(sys.argv[2])))
    s0, s1 = float(sys.argv[4]), float(sys.argv[5])
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast", "-pix_fmt", "yuv420p", sys.argv[3]], stdin=subprocess.PIPE)
    for i in range(int(FPS * s0), int(FPS * s1)):
        p.stdin.write(a.frame(i).tobytes())
    p.stdin.close(); sys.exit(p.wait())
