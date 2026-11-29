"""Bring a painted still to life as a seamless 60 s loop.
Usage: python3 animate_still.py IMAGE CONFIG.json OUT.mp4 [W H]
Config keys (pixel coords at 1920x1080):
  sky_bottom, fire [x0,y0,x1,y1], water y, water_x [x0,x1], sway [y_top, amp], zoom, shooting [[t,x,y,dx,dy],...]
"""
import sys, json, subprocess, numpy as np, cv2
W, H, FPS, LOOP = 1920, 1080, 24, 60.0
TAU = 2 * np.pi
def per(t, k, ph=0.0): return np.sin(TAU * k * t / LOOP + ph)

class Anim:
    def __init__(self, path, cfg):
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        s = max(W / w, H / h)
        im = cv2.resize(im, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_LANCZOS4)
        y0 = (im.shape[0] - H) // 2; x0 = (im.shape[1] - W) // 2
        self.img = im[y0:y0 + H, x0:x0 + W, ::-1].astype(np.float32) / 255
        self.cfg = cfg
        rng = np.random.default_rng(5)
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32); self.X, self.Y = X, Y
        luma = cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY)
        th = cv2.morphologyEx(luma, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        sb = cfg.get("sky_bottom", int(H * 0.6))
        star = np.clip((th - 0.04) * 6, 0, 1); star[sb:] = 0
        star = cv2.GaussianBlur(star, (0, 0), 0.8)
        self.G = 6
        grp = (cv2.resize(rng.random((H // 6 + 1, W // 6 + 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) * self.G).astype(int)
        self.star_layers = [(star * (grp == g))[..., None] for g in range(self.G)]
        self.sfreq = rng.integers(4, 14, self.G); self.sph = rng.random(self.G) * TAU
        self.fire = cfg.get("fire")
        if self.fire:
            fx0, fy0, fx1, fy1 = self.fire
            hsv = cv2.cvtColor((self.img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            warm = ((hsv[..., 0] < 30) & (hsv[..., 2] > 150)).astype(np.float32)
            box = np.zeros((H, W), np.float32); box[fy0:fy1, fx0:fx1] = 1
            self.flame = cv2.GaussianBlur(warm * box, (0, 0), 2)
            cx, cy = (fx0 + fx1) / 2, (fy0 + fy1) / 2
            self.fcx, self.fcy, self.fw = cx, fy1, fx1 - fx0
            self.glow = np.exp(-(((X - cx) / (self.fw * 3.5)) ** 2 + ((Y - cy) / (self.fw * 2.2)) ** 2))[..., None]
            n = 40
            self.e_ph = rng.random(n); self.e_k = rng.integers(3, 7, n)
            self.e_x = rng.normal(0, self.fw * 0.15, n); self.e_dr = rng.normal(0, self.fw * 0.4, n)
            self.e_h = rng.uniform(1.5, 4.5, n) * self.fw
        self.shoot = cfg.get("shooting", [[13, 500, 120, 700, 260], [44, 1400, 90, -600, 300]])

    def flick(self, t):
        return 1 + 0.10 * per(t, 151, 1) + 0.07 * per(t, 233, 2) + 0.05 * per(t, 311, 4) + 0.04 * per(t, 47)

    def frame(self, i):
        t = i / FPS
        img = self.img.copy(); cfg = self.cfg
        mapx = mapy = None
        if "sway" in cfg or "water" in cfg:
            mapx = self.X.copy(); mapy = self.Y.copy()
        if "sway" in cfg:
            yt, amp = cfg["sway"]
            k = np.clip((self.Y - yt) / (H - yt), 0, 1) ** 1.5
            wave = np.sin(TAU * 3 * t / LOOP - self.X / 300) * 0.7 + np.sin(TAU * 7 * t / LOOP - self.X / 110) * 0.3
            mapx -= amp * k * wave
        if "water" in cfg:
            wy = cfg["water"]; x0, x1 = cfg.get("water_x", [0, W])
            d = np.clip((self.Y - wy) / (H - wy), 0, 1) * (self.Y > wy) * (self.X >= x0) * (self.X < x1)
            ph = TAU * 4 * t / LOOP
            mapx += d * (1.0 + 4 * d) * np.sin(self.Y * 0.12 - ph * 2 + self.X * 0.004)
            mapy += d * (0.4 + 1.5 * d) * np.sin(self.X * 0.02 + ph)
        if mapx is not None:
            img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        for g in range(self.G):
            a = 0.55 * np.sin(TAU * self.sfreq[g] * t / LOOP + self.sph[g])
            img += self.star_layers[g] * img * a
        if self.fire:
            f = self.flick(t)
            img += self.flame[..., None] * img * (f - 1) * 2.5
            img *= 1 + self.glow * (f - 1) * 0.6
            p = (self.e_k * t / LOOP + self.e_ph) % 1.0
            ex = self.fcx + self.e_x + self.e_dr * p + 0.1 * self.fw * np.sin(TAU * p * 2 + self.e_ph * 9)
            ey = self.fcy - self.fw * 0.5 - self.e_h * p
            al = (1 - p) ** 1.5 * np.sin(np.pi * np.minimum(p * 6, 1))
            r = max(1, int(self.fw / 60))
            for j in range(len(p)):
                if al[j] > 0.03:
                    cv2.circle(img, (int(ex[j]), int(ey[j])), r, (1.0 * al[j], 0.6 * al[j], 0.2 * al[j]), -1, cv2.LINE_AA)
        for t0, x0, y0, vx, vy in self.shoot:
            if t0 <= t < t0 + 1.0:
                q = t - t0; hx, hy = x0 + vx * q, y0 + vy * q
                n = np.hypot(vx, vy); ux, uy = vx / n, vy / n; a = np.sin(np.pi * q)
                for s0 in np.linspace(0, 1, 24, endpoint=False):
                    s1 = s0 + 1 / 24; c = (1 - s0) * a
                    cv2.line(img, (int(hx - ux * 220 * s0), int(hy - uy * 220 * s0)), (int(hx - ux * 220 * s1), int(hy - uy * 220 * s1)),
                             (0.95 * c, 0.97 * c, c), max(1, int(3 * (1 - s0))), cv2.LINE_AA)
        z = 1 + cfg.get("zoom", 0.012) * (0.5 - 0.5 * np.cos(TAU * t / LOOP))
        if z != 1:
            M = cv2.getRotationMatrix2D((W / 2, H * 0.55), 0, z)
            img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)

if __name__ == "__main__":
    if sys.argv[1] == "still":
        a = Anim(sys.argv[2], json.load(open(sys.argv[3])))
        cv2.imwrite(sys.argv[5], a.frame(int(float(sys.argv[4]) * FPS))[..., ::-1]); sys.exit()
    a = Anim(sys.argv[1], json.load(open(sys.argv[2])))
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", sys.argv[3]], stdin=subprocess.PIPE)
    for i in range(int(FPS * LOOP)):
        p.stdin.write(a.frame(i).tobytes())
    p.stdin.close(); sys.exit(p.wait())
