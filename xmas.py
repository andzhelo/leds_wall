#!/usr/bin/env python3
"""
xmas.py - a Christmas scene for the 30x120 Niji LED wall.

A tall, narrow wall is the right shape for a Christmas tree, so the tree gets
almost all of it: star on top, five tiers of branches, a garland of lights that
cycles through four patterns, and snow that falls past it and slowly piles up
on the ground.

Every so often Santa flies through. A sleigh train is long and horizontal, and
the wall is only 30 pixels wide, so instead of crossing the screen he spirals
*around* the tree from the bottom to the top: the reindeer pass in front of the
branches, disappear behind them, and come back round the other side.

    python3 xmas.py
    python3 xmas.py --bri 0.8 --santa-every 30
    python3 xmas.py --no-santa
    python3 xmas.py --preview xmas.png          # no wall needed: writes a contact sheet

No camera and no gamepad, so it runs anywhere on the LAN. On the Pi:

    sudo systemctl stop 'led@*.service'; sudo systemctl start led@xmas

Requires: numpy
"""
import argparse
import math
import signal
import struct
import time
import zlib

import numpy as np

from wall import DDP, HOST, W, H

CX = (W - 1) / 2.0                 # 14.5: the tree's axis sits between two columns

# ----------------------------------------------------------------------------
# Layout (rows, y=0 at the top)
# ----------------------------------------------------------------------------
STAR_Y = 8                         # top row of the star
TREE_TOP = 15                      # apex of the top tier
TREE_BOT = 101                     # last row of branches
GROUND_BASE = 8.0                  # rows of snow on the ground at the start
GROUND_MAX = 14.0                  # the pile stops growing here, then settles back

# (rows tall, half-width at the bottom of the tier). Each tier starts at 45% of
# the previous tier's width, which is what gives the tree its sawtooth outline.
TIERS = [(13, 5.0), (15, 7.5), (17, 10.0), (19, 12.2), (22, 14.0)]

# The wall usually runs at ~40% brightness, so anything near black just looks
# switched off. Greens and the sky are deliberately brighter than they "should" be.
SKY_TOP = np.array([2, 4, 22], np.float32)
SKY_BOT = np.array([9, 12, 40], np.float32)
GREEN_DARK = np.array([4, 70, 22], np.float32)
GREEN_LIGHT = np.array([20, 150, 45], np.float32)
TRUNK = np.array([105, 60, 25], np.float32)
SNOW = np.array([190, 205, 235], np.float32)
STAR_COL = np.array([255, 200, 40], np.float32)

BULB_COLS = np.array([
    [255, 30, 20],     # red
    [255, 170, 20],    # gold
    [40, 90, 255],     # blue
    [255, 40, 180],    # magenta
    [20, 220, 200],    # cyan
], np.float32)

MODE_SECONDS = 12.0                # how long each garland pattern runs
MODES = ("twinkle", "chase", "groups", "breathe")


# ----------------------------------------------------------------------------
# Sprites. Drawn facing right; '.' is transparent.
# ----------------------------------------------------------------------------
PALETTE = {
    "B": (165, 95, 40),      # reindeer body
    "b": (110, 60, 25),      # reindeer legs
    "a": (215, 180, 110),    # antlers
    "n": (60, 30, 15),       # ordinary nose
    "N": (255, 20, 10),      # Rudolph's nose
    "R": (235, 20, 20),      # Santa's suit
    "w": (245, 245, 245),    # fur trim / beard
    "f": (240, 170, 130),    # face
    "S": (150, 10, 30),      # sleigh body
    "G": (255, 190, 40),     # runners
    "g": (30, 170, 60),      # sack of presents
}

DEER_FRAMES = [
    ["....aa",
     "....Bn",
     "BBBBB.",
     "BBBB..",
     "b..b.."],
    ["....aa",
     "....Bn",
     "BBBBB.",
     "BBBB..",
     ".bb..."],
]

SLEIGH = [
    "...Rw..",
    "gg.fw..",
    "ggRRR.G",
    "SSSSSSG",
    ".GGGGG.",
]


def make_sprite(rows, swap=None):
    """ASCII art -> (rgb float32 (h,w,3), mask bool (h,w))."""
    h, w = len(rows), len(rows[0])
    rgb = np.zeros((h, w, 3), np.float32)
    mask = np.zeros((h, w), bool)
    for y, row in enumerate(rows):
        for x, ch in enumerate(row):
            if ch == ".":
                continue
            ch = (swap or {}).get(ch, ch)
            rgb[y, x] = PALETTE[ch]
            mask[y, x] = True
    return rgb, mask


def blit(frame, sprite, cx, cy, flip=False, gain=1.0):
    """Draw a sprite centred on (cx, cy), clipped to the panel.

    The bounds are worked out explicitly: a slice built from a negative start
    would silently wrap round and paint the far side of the panel.
    """
    rgb, mask = sprite
    if flip:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
    h, w = mask.shape
    x0 = int(round(cx - (w - 1) / 2.0))
    y0 = int(round(cy - (h - 1) / 2.0))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = min(w, W - x0), min(h, H - y0)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    dst = frame[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
    m = mask[sy0:sy1, sx0:sx1]
    dst[m] = rgb[sy0:sy1, sx0:sx1][m] * gain


# ----------------------------------------------------------------------------
# The tree: built once, lit every frame.
# ----------------------------------------------------------------------------
def tree_half_widths():
    """Half-width of the tree at every row; -1 where there is no tree."""
    hw = np.full(H, -1.0, np.float32)
    y = TREE_TOP
    prev_end = 0.0
    for rows, end in TIERS:
        start = prev_end * 0.45
        # tiers overlap the one above by two rows so there is no gap at the joins
        for i in range(-2 if prev_end else 0, rows):
            yy = y + i
            if 0 <= yy < H:
                frac = max(0.0, i / (rows - 1))
                hw[yy] = max(hw[yy], start + (end - start) * frac)
        y += rows
        prev_end = end
    return hw


class Tree:
    def __init__(self, rng):
        self.hw = tree_half_widths()
        xs = np.arange(W, dtype=np.float32)
        dx = np.abs(xs[None, :] - CX)
        self.mask = dx <= self.hw[:, None]

        # Brighter down the middle, darker toward the tips, with a fixed grain
        # so the green reads as needles instead of a flat fill.
        edge = np.clip(dx / np.maximum(self.hw[:, None], 1.0), 0, 1)
        grain = rng.uniform(0.82, 1.12, (H, W)).astype(np.float32)
        shade = (1.0 - 0.75 * edge ** 1.5)[..., None]
        self.rgb = (GREEN_DARK + (GREEN_LIGHT - GREEN_DARK) * shade) * grain[..., None]

        # A dusting of snow on the upper edge of the branches.
        above = np.zeros_like(self.mask)
        above[1:] = self.mask[:-1]
        top_edge = self.mask & ~above
        dusted = top_edge & (rng.random((H, W)) < 0.6)
        self.rgb[dusted] = self.rgb[dusted] * 0.35 + SNOW * 0.65

        # Trunk: four columns, from the last branch row down into the snow.
        self.trunk = np.zeros((H, W), bool)
        self.trunk[TREE_BOT:H, 13:17] = True
        self.trunk &= ~self.mask

        self.bulbs = self._place_bulbs()
        n = len(self.bulbs)
        self.bulb_col = np.arange(n) % len(BULB_COLS)
        self.bulb_phase = rng.uniform(0, 2 * math.pi, n).astype(np.float32)
        self.bulb_speed = rng.uniform(1.5, 4.0, n).astype(np.float32)
        self.bulb_level = np.full(n, 0.5, np.float32)

        self.star = self._star_mask()
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        d2 = (xx - CX) ** 2 + (yy - (STAR_Y + 2.5)) ** 2
        self.star_halo = np.exp(-d2 / 14.0)[..., None]

    def _place_bulbs(self):
        """Bulbs along diagonal garlands, as if one string were wound round the tree."""
        bulbs = []
        for a in range(TREE_TOP + 6, TREE_BOT + 8, 11):
            for x in range(1, W - 1, 3):
                y = int(round(a + 0.42 * (x - CX)))
                if not (0 <= y < H):
                    continue
                # keep a pixel clear of the outline so bulbs sit on the tree, not its edge
                if abs(x - CX) <= self.hw[y] - 1.0:
                    bulbs.append((y, x))
        return bulbs

    @staticmethod
    def _star_mask():
        art = ["..XX..",
               "..XX..",
               "XXXXXX",
               ".XXXX.",
               ".X..X."]
        m = np.zeros((H, W), bool)
        for j, row in enumerate(art):
            for i, ch in enumerate(row):
                if ch == "X":
                    m[STAR_Y + j, 12 + i] = True
        return m

    def bulb_targets(self, t):
        """Target brightness per bulb and the colour index to show, for time t."""
        mode = MODES[int(t / MODE_SECONDS) % len(MODES)]
        idx = np.arange(len(self.bulbs), dtype=np.float32)
        col = self.bulb_col
        if mode == "twinkle":
            level = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(self.bulb_speed * t + self.bulb_phase)) ** 2
        elif mode == "chase":
            level = 0.12 + 0.88 * (0.5 + 0.5 * np.cos(2 * math.pi * (idx / 6.0 - t * 1.2))) ** 3
        elif mode == "groups":
            active = int(t / 0.7) % len(BULB_COLS)
            level = np.where(col == active, 1.0, 0.10)
        else:  # breathe: the whole string swells together and the colours rotate
            level = np.full(len(self.bulbs), 0.3 + 0.7 * (0.5 + 0.5 * math.sin(t * 1.8)))
            col = (col + int(t / 3.5)) % len(BULB_COLS)
        return level.astype(np.float32), col

    def draw(self, frame, t, dt):
        frame[self.trunk] = TRUNK
        frame[self.mask] = self.rgb[self.mask]

        # Ease toward the target so a pattern change fades instead of snapping.
        target, col = self.bulb_targets(t)
        self.bulb_level += (target - self.bulb_level) * min(1.0, dt * 10.0)
        glow = np.zeros_like(frame)
        for (y, x), level, c in zip(self.bulbs, self.bulb_level, col):
            rgb = BULB_COLS[c] * level
            frame[y, x] = rgb
            for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= yy < H and 0 <= xx < W and self.mask[yy, xx]:
                    glow[yy, xx] += rgb * 0.30
        frame += glow

        pulse = 0.78 + 0.22 * math.sin(t * 2.4)
        frame += self.star_halo * STAR_COL * 0.35 * pulse
        frame[self.star] = STAR_COL * pulse


# ----------------------------------------------------------------------------
# Snow: two depth layers of flakes, and a pile that grows where they land.
# ----------------------------------------------------------------------------
class Snow:
    def __init__(self, rng, n_back=16, n_front=14):
        self.rng = rng
        n = n_back + n_front
        self.front = np.arange(n) >= n_back
        self.x = rng.uniform(0, W, n).astype(np.float32)
        self.y = rng.uniform(-H, H, n).astype(np.float32)
        self.vy = np.where(self.front, rng.uniform(13, 20, n), rng.uniform(7, 11, n)).astype(np.float32)
        self.sway = rng.uniform(0.6, 1.6, n).astype(np.float32)
        self.phase = rng.uniform(0, 2 * math.pi, n).astype(np.float32)
        self.bright = np.where(self.front, rng.uniform(0.75, 1.0, n), rng.uniform(0.3, 0.5, n)).astype(np.float32)
        # a slightly lumpy starting surface looks more like snow than a ruler line
        self.base = GROUND_BASE + np.sin(np.arange(W) * 0.45) * 0.8 + rng.uniform(-0.3, 0.3, W)
        self.height = self.base.astype(np.float32).copy()
        self.settling = False

    def step(self, t, dt):
        self.y += self.vy * dt
        self.x += np.sin(t * self.sway + self.phase) * 2.2 * dt
        self.x %= W
        col = np.clip(self.x.astype(int), 0, W - 1)
        landed = self.y >= H - self.height[col]
        for i in np.nonzero(landed)[0]:
            if not self.settling:
                self.height[col[i]] += 0.12
            self.y[i] = self.rng.uniform(-12, -1)
            self.x[i] = self.rng.uniform(0, W)

        # Snow slides off any column that stands more than a row above its neighbour.
        for x in range(W):
            for nx in (x - 1, x + 1):
                if 0 <= nx < W and self.height[x] - self.height[nx] > 1.0:
                    self.height[x] -= 0.05
                    self.height[nx] += 0.05

        # Once the drift is full, let it sink back so there is always room to pile up.
        if not self.settling and self.height.min() >= GROUND_MAX:
            self.settling = True
        if self.settling:
            self.height += (self.base - self.height) * min(1.0, dt / 12.0)
            if np.abs(self.height - self.base).max() < 0.2:
                self.settling = False
        np.clip(self.height, 0, GROUND_MAX + 1.0, out=self.height)

    def draw_flakes(self, frame, front):
        sel = (self.front == front) & (self.y >= 0) & (self.y < H)
        ys = self.y[sel].astype(int)
        xs = np.clip(self.x[sel].astype(int), 0, W - 1)
        level = self.bright[sel][:, None]
        frame[ys, xs] = np.maximum(frame[ys, xs], SNOW * level)

    def draw_ground(self, frame, t):
        top = H - np.round(self.height).astype(int)          # first snowy row per column
        rows = np.arange(H)[:, None]
        ground = rows >= top[None, :]
        depth = np.clip((rows - top[None, :]) / 6.0, 0, 1)   # a little darker deeper down
        frame[ground] = (SNOW * (1.0 - 0.3 * depth)[..., None])[ground]
        # a few glints travelling along the crest
        for x in range(W):
            if math.sin(t * 1.7 + x * 2.3) > 0.93 and 0 <= top[x] < H:
                frame[top[x], x] = (255, 255, 255)


# ----------------------------------------------------------------------------
# Santa: a sleigh train that winds its way up the tree.
# ----------------------------------------------------------------------------
class Santa:
    """The sleigh train zigzags up the tree: left-to-right across the front of
    the branches, right-to-left behind them, a little higher on every pass.

    A true circular orbit bunches the train up at the sides, where sideways
    motion drops to zero, so the path keeps a constant sideways speed and turns
    round beyond the edge of the tree (off the panel entirely, lower down).
    """
    SPEED = 1.7          # radians per second; one pass across the tree is pi
    CLIMB = 4.6          # rows gained per radian
    SPACING = 7.0        # pixels between one animal and the next
    START_Y = 104.0      # height where the train comes in from the right

    def __init__(self, tree, rng):
        self.tree = tree
        self.rng = rng
        self.deer = [make_sprite(f) for f in DEER_FRAMES]
        self.rudolph = [make_sprite(f, swap={"n": "N"}) for f in DEER_FRAMES]
        self.sleigh = make_sprite(SLEIGH)
        self.active = False
        self.theta = 0.0
        self.sparks = []         # [x, y, age, back]

    def start(self):
        self.active = True
        self.theta = 0.0

    def _radius(self, y):
        """How far either side of the trunk the path reaches at height y."""
        return float(np.clip(self.tree.hw[int(np.clip(y, 0, H - 1))] + 6.0, 9.0, 17.0))

    def _position(self, lag):
        """(x, y, behind_tree) for a train member `lag` radians behind the leader."""
        th = self.theta - lag
        y = self.START_Y - self.CLIMB * th
        radius = self._radius(y)
        u = th / math.pi
        if u < 0:                      # not on the path yet: still out past the right edge
            return CX + radius * (1.0 - 2.0 * u), y, True
        n, f = int(u), u - int(u)
        if n % 2 == 0:                 # even passes go behind the tree, right to left
            return CX + radius * (1.0 - 2.0 * f), y, True
        return CX - radius * (1.0 - 2.0 * f), y, False

    def _lags(self):
        """Angular gap for each member, so they stay ~SPACING pixels apart."""
        _, y, _ = self._position(0.0)
        step = self.SPACING * math.pi / (2.0 * self._radius(y))
        return [0.0, step, 2 * step, 3.25 * step]

    def step(self, t, dt):
        for s in self.sparks:
            s[2] += dt
            s[1] += 3.0 * dt
        self.sparks = [s for s in self.sparks if s[2] < 0.9]
        if not self.active:
            return
        self.theta += self.SPEED * dt
        x, y, back = self._position(self._lags()[-1])
        if y < -8:
            self.active = False
            return
        # glitter falling off the back of the sleigh
        if self.rng.random() < dt * 25:
            self.sparks.append([x + self.rng.uniform(-2, 2), y + self.rng.uniform(0, 2), 0.0, back])

    def draw(self, frame, t, back_layer):
        gain = 0.55 if back_layer else 1.0
        for x, y, age, back in self.sparks:
            if back != back_layer:
                continue
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H:
                frame[yi, xi] = np.maximum(frame[yi, xi], STAR_COL * (1.0 - age / 0.9) * gain)
        if not self.active:
            return
        gallop = int(t * 6) % 2
        for k, lag in enumerate(self._lags()):
            x, y, back = self._position(lag)
            if back != back_layer:
                continue
            y += math.sin(t * 6 + k * 1.3) * 0.6
            if k == 0:
                sprite = self.rudolph[gallop]
            elif k < 3:
                sprite = self.deer[(gallop + k) % 2]
            else:
                sprite = self.sleigh
            # sprites are drawn facing right; the pass behind the tree runs right to left
            blit(frame, sprite, x, y, flip=back, gain=gain)


# ----------------------------------------------------------------------------
# Scene
# ----------------------------------------------------------------------------
class Scene:
    def __init__(self, santa_every=45.0, santa_first=6.0, seed=None):
        rng = np.random.default_rng(seed)
        self.rng = rng
        self.t = 0.0
        self.tree = Tree(rng)
        self.snow = Snow(rng)
        self.santa = Santa(self.tree, rng)
        self.santa_every = santa_every
        self.next_santa = santa_first if santa_every > 0 else math.inf

        grad = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
        self.sky = np.broadcast_to(SKY_TOP + (SKY_BOT - SKY_TOP) * grad, (H, W, 3)).copy()

        # a handful of stars in the sky either side of the tree
        self.stars = []
        while len(self.stars) < 14:
            y, x = int(rng.integers(0, TREE_BOT - 10)), int(rng.integers(0, W))
            if not self.tree.mask[y, x] and not self.tree.star[y, x]:
                self.stars.append((y, x, rng.uniform(0, 6.28), rng.uniform(0.6, 2.0)))

    def step(self, dt):
        self.t += dt
        self.snow.step(self.t, dt)
        if not self.santa.active and self.t >= self.next_santa:
            self.santa.start()
            self.next_santa = self.t + self.santa_every
        self.santa.step(self.t, dt)
        return self.render(dt)

    def render(self, dt):
        t = self.t
        frame = self.sky.copy()
        for y, x, phase, speed in self.stars:
            frame[y, x] += np.float32(70.0 * (0.5 + 0.5 * math.sin(t * speed + phase)) ** 2)
        self.snow.draw_flakes(frame, front=False)
        self.santa.draw(frame, t, back_layer=True)
        self.tree.draw(frame, t, dt)
        self.santa.draw(frame, t, back_layer=False)
        self.snow.draw_ground(frame, t)
        self.snow.draw_flakes(frame, front=True)
        return frame


# ----------------------------------------------------------------------------
# Preview: a contact sheet as a PNG, written with the standard library only.
# ----------------------------------------------------------------------------
def write_png(path, img):
    """img: (h, w, 3) uint8."""
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw, 6)))
        f.write(chunk(b"IEND", b""))


def preview(path, scene, fps, seconds, shots=8, scale=5):
    """Run the scene offline and save `shots` evenly spaced frames side by side."""
    total = int(seconds * fps)
    wanted = {int((i + 1) * total / shots) - 1 for i in range(shots)}
    frames = []
    for i in range(total):
        frame = scene.step(1.0 / fps)
        if i in wanted:
            frames.append(np.clip(frame, 0, 255).astype(np.uint8))
    gap = np.full((H, 2, 3), 40, np.uint8)
    strip = []
    for f in frames:
        strip += [f, gap]
    sheet = np.concatenate(strip[:-1], axis=1)
    sheet = sheet.repeat(scale, axis=0).repeat(scale, axis=1)
    write_png(path, sheet)
    print(f"wrote {path}  ({len(frames)} frames over {seconds:.0f}s)")


def main():
    p = argparse.ArgumentParser(description="Christmas tree, snow and a Santa fly-by for the 30x120 Niji wall.")
    p.add_argument("--host", default=HOST)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--bri", type=float, default=1.0, help="brightness 0..1")
    p.add_argument("--duration", type=float, default=0, help="seconds (0 = forever)")
    p.add_argument("--santa-every", type=float, default=45.0, help="seconds between Santa fly-bys")
    p.add_argument("--santa-first", type=float, default=6.0, help="seconds before the first fly-by")
    p.add_argument("--no-santa", action="store_true", help="tree and snow only")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--preview", metavar="PNG", default=None,
                   help="render offline to a contact-sheet PNG instead of driving the wall")
    args = p.parse_args()

    scene = Scene(santa_every=0 if args.no_santa else args.santa_every,
                  santa_first=args.santa_first, seed=args.seed)

    if args.preview:
        preview(args.preview, scene, args.fps, args.duration or 24.0)
        return

    # systemd stops the service with SIGTERM; leave the loop instead of dying mid-frame
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)

    ddp = DDP(host=args.host)
    frame_dt = 1.0 / args.fps
    print(f"-> xmas  ({args.fps} fps, bri {args.bri:.2f}, host {args.host})  Ctrl-C to stop")
    start = next_t = time.time()
    try:
        while running:
            frame = scene.step(frame_dt)
            ddp.send(frame * args.bri)
            next_t += frame_dt
            sleep = next_t - time.time()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.time()          # fell behind: don't try to catch up in a burst
            if args.duration and time.time() - start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    ddp.send(np.zeros((H, W, 3), np.uint8))


if __name__ == "__main__":
    main()
