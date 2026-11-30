"""Upgraded living-painting rig (v2): seamless 60 s loop.
Adds over v1: turbulent flame motion, rising smoke, glowing embers, drifting cloud veil,
2.5D parallax camera (sky / land / foreground move at different speeds), firelight flicker.
Usage: python3 animate2.py IMAGE CONFIG.json OUT.mp4 [seconds]   |   still IMAGE CONFIG.json t OUT.png
"""
import sys, json, subprocess, numpy as np, cv2
W, H, FPS, LOOP = 1920, 1080, 24, 60.0
TAU = 2 * np.pi
def per(t, k, ph=0.0): return np.sin(TAU * k * t / LOOP + ph)

def tile_noise(h, w, scale, rng, octaves=3):
    """Tileable smooth noise in [0,1] (wraps in both axes)."""
    out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(octaves):
        gh, gw = max(2, int(h / scale * 2**o)), max(2, int(w / scale * 2**o))
        g = rng.random((gh, gw)).astype(np.float32)
        g = np.vstack([g, g[:1]]); g = np.hstack([g, g[:, :1]])
        up = cv2.resize(g, (w + w // gw, h + h // gh), interpolation=cv2.INTER_CUBIC)[:h, :w]
        out += amp * up; tot += amp; amp *= 0.5
    out /= tot; return (out - out.min()) / (np.ptp(out) + 1e-6)

class Anim:
    def __init__(self, path, cfg):
        im = cv2.imread(path, cv2.IMREAD_COLOR); h, w = im.shape[:2]
        s = max(W / w, H / h) * 1.04  # overscan for camera moves
        im = cv2.resize(im, (int(np.ceil(w * s)), int(np.ceil(h * s))), interpolation=cv2.INTER_LANCZOS4)
        self.big = im[..., ::-1].astype(np.float32) / 255
        self.BH, self.BW = self.big.shape[:2]
        self.cfg = cfg; rng = np.random.default_rng(5)
        Y, X = np.mgrid[0:self.BH, 0:self.BW].astype(np.float32); self.X, self.Y = X, Y
        sc = self.BW / W
        # depth layers: 0 sky, 1 land (horizon band), 2 foreground
        sky_y = cfg.get("sky_bottom", 600) * sc; fg_y = cfg.get("fg_top", 760) * sc
        luma = cv2.cvtColor(self.big, cv2.COLOR_RGB2GRAY)
        blue = (self.big[..., 2] > self.big[..., 0] + 0.06).astype(np.float32)
        skym = blue * (Y < sky_y)
        if "sky_exclude" in cfg:  # boxes (trees, people) never treated as sky
            for x0, y0, x1, y1 in cfg["sky_exclude"]: skym[int(y0*sc):int(y1*sc), int(x0*sc):int(x1*sc)] = 0
        self.skym = cv2.GaussianBlur(skym, (0, 0), 3)[..., None]
        self.fgm = cv2.GaussianBlur(((Y > fg_y)).astype(np.float32), (0, 0), 25)[..., None]
        # stars (twinkle groups)
        th = cv2.morphologyEx(luma, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        star = np.clip((th - 0.04) * 6, 0, 1) * self.skym[..., 0]
        self.G = 6
        grp = (cv2.resize(rng.random((self.BH // 6 + 1, self.BW // 6 + 1)).astype(np.float32), (self.BW, self.BH), interpolation=cv2.INTER_NEAREST) * self.G).astype(int)
        self.star_layers = [(star * (grp == g))[..., None] for g in range(self.G)]
        self.sfreq = rng.integers(4, 14, self.G); self.sph = rng.random(self.G) * TAU
        # drifting cloud veil (tileable, scrolls one full width per loop)
        self.veil = tile_noise(self.BH, self.BW, 420, rng, 4)
        self.veil = np.clip((self.veil - 0.55) * 2.2, 0, 1) * (Y < sky_y)
        # fire
        self.fire = cfg.get("fire")
        if self.fire:
            fx0, fy0, fx1, fy1 = [int(v * sc) for v in self.fire]; self.fb = (fx0, fy0, fx1, fy1)
            hsv = cv2.cvtColor((self.big * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
            warm = ((hsv[..., 0] < 32) & (hsv[..., 2] > 140)).astype(np.float32)
            box = np.zeros((self.BH, self.BW), np.float32); box[fy0:fy1, fx0:fx1] = 1
            self.flame = cv2.GaussianBlur(warm * box, (0, 0), 3)
            self.fcx, self.fcy, self.fw = (fx0 + fx1) / 2, fy1 - (fy1 - fy0) * 0.25, fx1 - fx0
            self.glow = np.exp(-(((X - self.fcx) / (self.fw * 3.2)) ** 2 + ((Y - self.fcy) / (self.fw * 2.2)) ** 2))[..., None]
            fh = fy1 - fy0
            self.turb = tile_noise(fh * 2, fx1 - fx0, max(8, (fx1 - fx0) / 4), rng, 3)  # scrolls upward
            self.smoke = tile_noise(int(fh * 3), int(self.fw * 1.6), self.fw / 2.5, rng, 3)
            self.ftot = int((fy1 - fy0) * self.cfg.get("flame_h", 1.3)); self.fbase = fy1 - int((fy1 - fy0) * 0.18)
            self.fHn = self.ftot * 2
            self.fn1 = tile_noise(self.fHn, fx1 - fx0, max(6, (fx1 - fx0) / 5), rng, 3)
            self.fn2 = tile_noise(self.fHn, fx1 - fx0, max(4, (fx1 - fx0) / 9), rng, 2)
            yy, xx = np.mgrid[0:self.ftot, 0:fx1 - fx0].astype(np.float32)
            self.fv = 1 - yy / self.ftot  # 0 bottom .. 1 top (flipped below)
            self.fv = self.fv[::-1] if False else (self.ftot - 1 - yy) / self.ftot
            self.fu = (xx - (fx1 - fx0) / 2) / ((fx1 - fx0) / 2)
            n = 90 if self.cfg.get("embers", True) else 0
            self.e_ph = rng.random(n); self.e_k = rng.integers(2, 6, n)
            self.e_x = rng.normal(0, self.fw * 0.12, n); self.e_dr = rng.normal(0, self.fw * 0.5, n)
            self.e_h = rng.uniform(1.5, 5.0, n) * self.fw; self.e_r = rng.uniform(0.6, 1.8, n)
        self.sway = cfg.get("sway"); self.water = cfg.get("water")
        self.shoot = cfg.get("shooting", [])
        self.sc = sc

    def flick(self, t):
        return 1 + 0.10 * per(t, 151, 1) + 0.07 * per(t, 233, 2) + 0.05 * per(t, 311, 4) + 0.04 * per(t, 47)

    def frame(self, i):
        t = i / FPS; img = self.big.copy(); sc = self.sc
        mapx = self.X.copy(); mapy = self.Y.copy()
        # parallax: sky drifts most, foreground least (camera slowly sliding)
        cam = per(t, 1)  # one gentle back-and-forth per loop
        mapx += cam * (14 * self.skym[..., 0] + 6 * (1 - self.skym[..., 0]) * (1 - self.fgm[..., 0]) + 2 * self.fgm[..., 0])
        if self.sway:
            yt, amp = self.sway; yt *= sc
            k = np.clip((self.Y - yt) / (self.BH - yt), 0, 1) ** 1.5
            wave = np.sin(TAU * 3 * t / LOOP - self.X / 300) * 0.7 + np.sin(TAU * 7 * t / LOOP - self.X / 110) * 0.3
            mapx -= amp * k * wave
        for lx0, ly0, lx1, ly1, lamp in self.cfg.get("leaf_sway", []):
            if not hasattr(self, '_lm'): self._lm = {}
            key = (lx0, ly0, lx1, ly1)
            if key not in self._lm:
                m = np.zeros((self.BH, self.BW), np.float32); m[int(ly0*sc):int(ly1*sc), int(lx0*sc):int(lx1*sc)] = 1
                self._lm[key] = cv2.GaussianBlur(m, (0, 0), 30)
            m = self._lm[key]
            mapx += lamp * m * (np.sin(TAU * 4 * t / LOOP + self.Y / 90) * 0.7 + np.sin(TAU * 9 * t / LOOP + self.X / 60) * 0.3)
            mapy += 0.5 * lamp * m * np.sin(TAU * 5 * t / LOOP + self.X / 120)
        if self.water:
            wy = self.water * sc; x0, x1 = [v * sc for v in self.cfg.get("water_x", [0, W])]
            d = np.clip((self.Y - wy) / (self.BH - wy), 0, 1) * (self.Y > wy) * (self.X >= x0) * (self.X < x1)
            ph = TAU * 4 * t / LOOP
            mapx += d * (1.0 + 4 * d) * np.sin(self.Y * 0.12 - ph * 2 + self.X * 0.004)
            mapy += d * (0.4 + 1.5 * d) * np.sin(self.X * 0.02 + ph)
        if self.fire:  # turbulent upward flow inside the flames
            fx0, fy0, fx1, fy1 = self.fb; fh = fy1 - fy0
            off = int((t / LOOP) * fh * 2 * 6) % (fh * 2)  # 6 full scrolls per loop
            tu = np.roll(self.turb, -off, axis=0)[:fh]
            m = self.flame[fy0:fy1, fx0:fx1]
            mapx[fy0:fy1, fx0:fx1] += (tu - 0.5) * 7 * m
            mapy[fy0:fy1, fx0:fx1] += (np.roll(tu, 13, axis=1) - 0.5) * 9 * m + 3 * m
        img = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        # cloud veil drifting across the sky (one width per loop -> seamless)
        sh = int((t / LOOP) * self.BW) % self.BW
        v = np.roll(self.veil, sh, axis=1)[..., None]
        img = img * (1 - 0.22 * v) + 0.22 * v * np.array([0.42, 0.48, 0.66], np.float32)
        for g in range(self.G):
            a = 0.55 * np.sin(TAU * self.sfreq[g] * t / LOOP + self.sph[g])
            img += self.star_layers[g] * img * a * (1 - 0.8 * v)
        if self.fire:
            f = self.flick(t)
            img += self.flame[..., None] * img * (f - 1) * 2.8
            img *= 1 + self.glow * (f - 1) * 0.7
            fx0, fy0, fx1, fy1 = self.fb; ft = self.ftot; Hn = self.fHn
            o1 = int((t / LOOP) * Hn * 30) % Hn; o2 = int((t / LOOP) * Hn * 45) % Hn
            n1 = np.roll(self.fn1, o1, axis=0)[:ft]; n2 = np.roll(self.fn2, o2, axis=0)[:ft]
            v = self.fv; sway = 0.18 * v * (np.sin(TAU * 17 * t / LOOP + v * 4) + 0.5 * np.sin(TAU * 29 * t / LOOP + v * 9))
            u = (self.fu - sway) / (0.95 - 0.6 * v)
            shape = np.exp(-u ** 2 * 2.2) * np.clip(1 - v, 0, 1) ** 0.7
            I = np.clip(shape * 1.9 - n1 * 0.85 - n2 * 0.35 + 0.05, 0, 1) * self.cfg.get("flame_gain", 1.0)
            ramp = np.array([0, .25, .5, .75, 1.0])
            cr = np.interp(I, ramp, [0, .75, 1.0, 1.0, 1.0]); cg = np.interp(I, ramp, [0, .12, .42, .75, .95]); cb = np.interp(I, ramp, [0, 0, .06, .25, .7])
            col = np.stack([cr, cg, cb], -1).astype(np.float32)
            a = (np.clip(I * 2.0, 0, 1) * np.clip(v / 0.18, 0, 1) ** 1.5 * np.clip((1 - np.abs(self.fu)) / 0.2, 0, 1))[..., None] * 0.85
            y0f = self.fbase - ft; ys = max(0, y0f)
            reg = img[ys:self.fbase, fx0:fx1]; c = col[ys - y0f:]; aa = a[ys - y0f:]
            img[ys:self.fbase, fx0:fx1] = reg * (1 - aa) + c * aa
            gl = np.zeros_like(img); gl[ys:self.fbase, fx0:fx1] = c * aa
            pad = int(self.fw * 1.2); gy0, gy1, gx0, gx1 = max(0, ys - pad), min(self.BH, self.fbase + pad), max(0, fx0 - pad), min(self.BW, fx1 + pad)
            img[gy0:gy1, gx0:gx1] += cv2.GaussianBlur(gl[gy0:gy1, gx0:gx1], (0, 0), max(3, self.fw / 10)) * 0.6
            if self.cfg.get('smoke', True):
                # smoke wisps rising
                fx0, fy0, fx1, fy1 = self.fb; sm = self.smoke; shh, sww = sm.shape
                off = int((t / LOOP) * shh * 3) % shh
                s = np.roll(sm, -off, axis=0)
                sy1 = fy0 + int((fy1 - fy0) * 0.3); sy0 = max(0, sy1 - shh); sx0 = int(self.fcx - sww / 2)
                s = s[shh - (sy1 - sy0):]
                fade = np.linspace(0, 1, s.shape[0])[:, None] ** 1.2 * np.hanning(sww)[None, :]
                alpha = np.clip((s - 0.45) * 1.6, 0, 1) * fade * 0.18
                reg = img[sy0:sy1, sx0:sx0 + sww]
                img[sy0:sy1, sx0:sx0 + sww] = reg * (1 - alpha[..., None]) + alpha[..., None] * np.array([0.55, 0.55, 0.62], np.float32)
            # embers with glow
            p = (self.e_k * t / LOOP + self.e_ph) % 1.0
            ex = self.fcx + self.e_x + self.e_dr * p + 0.12 * self.fw * np.sin(TAU * p * 2 + self.e_ph * 9)
            ey = self.fcy - self.fw * 0.4 - self.e_h * p
            al = (1 - p) ** 1.4 * np.sin(np.pi * np.minimum(p * 6, 1)) * (0.75 + 0.25 * np.sin(TAU * p * 9 + self.e_ph * 20))
            lay = np.zeros_like(img)
            for j in range(len(p)):
                if al[j] > 0.03:
                    r = max(1, int(self.e_r[j] * self.fw / 70))
                    cv2.circle(lay, (int(ex[j]), int(ey[j])), r, (1.0 * al[j], 0.55 * al[j], 0.15 * al[j]), -1, cv2.LINE_AA)
            img += lay + cv2.GaussianBlur(lay, (0, 0), 4) * 1.5
        for t0, x0, y0, vx, vy in self.shoot:
            if t0 <= t < t0 + 1.0:
                q = t - t0; hx, hy = (x0 + vx * q) * sc, (y0 + vy * q) * sc
                n = np.hypot(vx, vy); ux, uy = vx / n, vy / n; a = np.sin(np.pi * q)
                for s0 in np.linspace(0, 1, 24, endpoint=False):
                    s1 = s0 + 1 / 24; c = (1 - s0) * a
                    cv2.line(img, (int(hx - ux * 240 * s0), int(hy - uy * 240 * s0)), (int(hx - ux * 240 * s1), int(hy - uy * 240 * s1)),
                             (0.95 * c, 0.97 * c, c), max(1, int(3 * (1 - s0))), cv2.LINE_AA)
        # slow push-in, centred, periodic
        z = 1 + 0.02 * (0.5 - 0.5 * np.cos(TAU * t / LOOP))
        M = cv2.getRotationMatrix2D((self.BW / 2, self.BH * 0.55), 0, z)
        img = cv2.warpAffine(img, M, (self.BW, self.BH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        y0 = (self.BH - H) // 2; x0 = (self.BW - W) // 2
        return (np.clip(img[y0:y0 + H, x0:x0 + W], 0, 1) * 255 + 0.5).astype(np.uint8)

if __name__ == "__main__":
    if sys.argv[1] == "still":
        a = Anim(sys.argv[2], json.load(open(sys.argv[3])))
        cv2.imwrite(sys.argv[5], a.frame(int(float(sys.argv[4]) * FPS))[..., ::-1]); sys.exit()
    a = Anim(sys.argv[1], json.load(open(sys.argv[2])))
    s0, s1 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.0, LOOP)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", sys.argv[3]], stdin=subprocess.PIPE)
    for i in range(int(FPS * s0), int(FPS * s1)):
        p.stdin.write(a.frame(i).tobytes())
    p.stdin.close(); sys.exit(p.wait())
