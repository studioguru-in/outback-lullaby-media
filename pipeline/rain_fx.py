"""Video #3 effects on top of animate2.Anim: rain streaks in boxes, roof drips, lamp flicker,
distant lightning flashes, tea steam. All periodic over 60 s."""
import sys, json, subprocess, numpy as np, cv2
sys.path.insert(0, '/home/claude/ol')
import animate2 as A
W, H, FPS, LOOP, TAU = A.W, A.H, A.FPS, A.LOOP, A.TAU

class RainAnim(A.Anim):
    def __init__(self, path, cfg):
        super().__init__(path, cfg)
        rng = np.random.default_rng(9); sc = self.sc
        self.rain = []
        for bx in cfg.get("rain", []):
            x0, y0, x1, y1, dens, alpha = bx; x0, y0, x1, y1 = [int(v * sc) for v in (x0, y0, x1, y1)]
            h, w = y1 - y0, x1 - x0
            layer = np.zeros((h * 2, w), np.float32)
            for _ in range(int(w * h * 2 * dens / 4000)):
                x = rng.integers(0, w); y = rng.integers(0, h * 2); L = rng.integers(10, 26)
                cv2.line(layer, (int(x), int(y)), (int(x - L * 0.12), int(y + L)), float(rng.uniform(0.4, 1)), 1, cv2.LINE_AA)
            layer = cv2.GaussianBlur(layer, (0, 0), 0.6)
            m = np.ones((h, w), np.float32)
            for ex in cfg.get("rain_exclude", []):
                ex0, ey0, ex1, ey1 = [int(v * sc) for v in ex]
                ix0, iy0, ix1, iy1 = max(ex0, x0) - x0, max(ey0, y0) - y0, min(ex1, x1) - x0, min(ey1, y1) - y0
                if ix1 > ix0 and iy1 > iy0: m[iy0:iy1, ix0:ix1] = 0
            m = cv2.GaussianBlur(m, (0, 0), 6)
            self.rain.append((x0, y0, x1, y1, layer, alpha, m))
        self.drips = []
        for dx, dy0, dy1 in cfg.get("drips", []):
            self.drips.append((dx * sc, dy0 * sc, dy1 * sc, rng.random(), int(rng.integers(8, 14))))
        self.lamps = []
        Y, X = self.Y, self.X
        for lx, ly, r in cfg.get("lamps", []):
            lx, ly, r = lx * sc, ly * sc, r * sc
            self.lamps.append(np.exp(-(((X - lx) / r) ** 2 + ((Y - ly) / r) ** 2))[..., None])
        self.light = None
        if "lightning" in cfg:
            x0, y0, x1, y1 = [int(v * sc) for v in cfg["lightning"]]
            m = np.zeros((self.BH, self.BW), np.float32); m[y0:y1, x0:x1] = 1
            self.light = cv2.GaussianBlur(m, (0, 0), 40)[..., None]
            self.flash_t = cfg.get("flash_t", [14, 41])
        self.steam = None
        if "steam" in cfg:
            sx, sy, sw = cfg["steam"]; self.steam = (sx * sc, sy * sc, int(sw * sc))
            self.steam_n = A.tile_noise(int(sw * sc * 3), int(sw * sc), sw * sc / 3, rng, 3)

    def frame(self, i):
        img = super().frame(i).astype(np.float32) / 255  # already camera-cropped to W x H
        t = i / FPS
        ox = (self.BW - W) // 2; oy = (self.BH - H) // 2
        for x0, y0, x1, y1, layer, alpha, m in self.rain:
            h = y1 - y0; off = int((t / LOOP) * h * 2 * 40) % (h * 2)  # 40 falls per loop
            r = np.roll(layer, off, axis=0)[:h] * m
            X0, Y0 = x0 - ox, y0 - oy
            xs, ys = max(0, X0), max(0, Y0); xe, ye = min(W, X0 + (x1 - x0)), min(H, Y0 + h)
            if xe > xs and ye > ys:
                rr = r[ys - Y0:ye - Y0, xs - X0:xe - X0][..., None]
                img[ys:ye, xs:xe] = img[ys:ye, xs:xe] * (1 - alpha * rr) + alpha * rr * np.array([0.75, 0.8, 0.95], np.float32)
        for dx, dy0, dy1, ph, k in self.drips:
            p = (k * t / LOOP + ph) % 1.0
            y = dy0 + (dy1 - dy0) * p ** 2; a = np.sin(np.pi * min(1, p * 1.2))
            cv2.line(img, (int(dx - ox), int(y - oy - 10)), (int(dx - ox), int(y - oy)), (0.8 * a, 0.85 * a, 1.0 * a), 2, cv2.LINE_AA)
        for g in self.lamps:
            f = 1 + 0.05 * A.per(t, 97, 1) + 0.04 * A.per(t, 173, 3) + 0.03 * A.per(t, 41)
            img *= 1 + g[oy:oy + H, ox:ox + W] * (f - 1) * 2.5
        if self.light is not None:
            fl = 0
            for tf in self.flash_t:
                d = t - tf
                if 0 <= d < 0.9: fl += np.exp(-d * 6) * (0.6 + 0.4 * np.sin(d * 50) ** 2)
            if fl > 0: img = img + self.light[oy:oy + H, ox:ox + W] * fl * 0.35 * np.array([0.7, 0.72, 1.0], np.float32)
        if self.steam is not None:
            sx, sy, sw = self.steam; n = self.steam_n; sh = n.shape[0]
            off = int((t / LOOP) * sh * 4) % sh
            s = np.roll(n, -off, axis=0)
            fade = np.linspace(0, 1, sh)[:, None] ** 1.5 * np.hanning(sw)[None, :]
            a = np.clip((s - 0.45) * 2, 0, 1) * fade * 0.28
            X0, Y0 = int(sx - sw / 2 - ox), int(sy - sh - oy)
            if Y0 >= 0 and X0 >= 0:
                reg = img[Y0:Y0 + sh, X0:X0 + sw]
                img[Y0:Y0 + sh, X0:X0 + sw] = reg * (1 - a[..., None]) + a[..., None] * 0.85
        return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)

if __name__ == "__main__":
    if sys.argv[1] == "still":
        a = RainAnim(sys.argv[2], json.load(open(sys.argv[3])))
        cv2.imwrite(sys.argv[5], a.frame(int(float(sys.argv[4]) * FPS))[..., ::-1]); sys.exit()
    a = RainAnim(sys.argv[1], json.load(open(sys.argv[2])))
    s0, s1 = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (0.0, LOOP)
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", sys.argv[3]], stdin=subprocess.PIPE)
    for i in range(int(FPS * s0), int(FPS * s1)):
        p.stdin.write(a.frame(i).tobytes())
    p.stdin.close(); sys.exit(p.wait())
