#!/usr/bin/env python3
"""Astral Age Sprint — "Four Ages of the Traveller".

Original 60-second vertical video (720x1280 @ 15fps source, encoded 24fps),
built from scratch with numpy + PIL. All visuals and audio are generated
here: no borrowed footage, art, music or samples.

Four ages, 15 seconds each, one hooded traveller crossing a chrome valley
while time rushes past:
  0-15s  DAWN      rose-gold sunrise, giant nebula sun, traveller at the gate
  15-30s NOON      chrome noon, mirror bridge, sigils begin to glow
  30-45s DUSK      violet dusk, traveller lights the sigils one by one
  45-60s STAR-RISE indigo night, portal, sigils rise and become a
          constellation shaped like the traveller itself
"""
import math
import os
import struct
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

W, H = 720, 1280
FPS = 15
DUR = 60
NFRAMES = FPS * DUR
FRAMES_DIR = "/tmp/astral_frames"
AUDIO_PATH = "/tmp/astral_audio.wav"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

rng = np.random.default_rng(20261207)

# ---------------------------------------------------------------- palettes
# (sky top, sky mid, horizon, ground top, ground bottom, rim light, sun)
AGES = [
    dict(name="DAWN",
         sky=[(42, 26, 74), (179, 74, 110), (255, 179, 107)],
         ground=[(38, 20, 52), (16, 8, 26)],
         rim=(255, 190, 130), sun=(255, 205, 140), sun_r=210,
         sun_xy=(0.50, 0.62), stars=60, mist=(255, 170, 120)),
    dict(name="NOON",
         sky=[(26, 42, 94), (74, 122, 179), (159, 216, 232)],
         ground=[(52, 74, 96), (18, 26, 40)],
         rim=(200, 230, 255), sun=(255, 250, 225), sun_r=110,
         sun_xy=(0.68, 0.22), stars=25, mist=(190, 220, 240)),
    dict(name="DUSK",
         sky=[(26, 15, 58), (106, 42, 138), (255, 122, 92)],
         ground=[(40, 20, 60), (14, 8, 26)],
         rim=(200, 140, 255), sun=(255, 140, 110), sun_r=150,
         sun_xy=(0.30, 0.58), stars=160, mist=(190, 130, 220)),
    dict(name="STAR-RISE",
         sky=[(5, 5, 20), (26, 26, 74), (58, 42, 106)],
         ground=[(22, 18, 48), (8, 6, 18)],
         rim=(140, 220, 255), sun=(200, 220, 255), sun_r=70,
         sun_xy=(0.78, 0.18), stars=320, mist=(140, 160, 255)),
]

SIGIL_COLORS = [(255, 120, 180), (255, 200, 90), (120, 255, 190),
                (140, 180, 255), (220, 140, 255)]
SIGIL_X = [150, 255, 360, 465, 570]
SIGIL_Y = 1060
IGNITE_T = [32.0, 35.0, 38.0, 41.0, 44.0]  # dusk: one by one

HORIZON = 820


def vgrad(colors, h=H, w=W):
    """Vertical gradient through color stops (numpy, vectorised)."""
    ys = np.linspace(0, 1, h)
    stops = np.linspace(0, 1, len(colors))
    img = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        vals = [col[c] for col in colors]
        img[:, :, c] = np.interp(ys, stops, vals)[:, None]
    return img


def nebula_blobs(w, h, blobs, seed):
    """Soft gaussian colour blobs -> (h, w, 3) float 0..255."""
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = np.zeros((h, w, 3), dtype=np.float32)
    for (cx, cy, rad, col, amp) in blobs:
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad)))
        for c in range(3):
            out[:, :, c] += g * col[c] * amp
    return np.clip(out, 0, 255)


def build_sky(age):
    base = vgrad(age["sky"])
    seed = 100 + AGES.index(age)
    blobs = [
        (W * 0.22, H * 0.18, 260, (255, 120, 160), 0.55),
        (W * 0.80, H * 0.30, 300, (120, 140, 255), 0.50),
        (W * 0.55, H * 0.08, 220, (255, 200, 140), 0.35),
        (W * 0.10, H * 0.45, 200, (180, 90, 220), 0.40),
    ]
    if age["name"] == "STAR-RISE":
        blobs += [(W * 0.7, H * 0.12, 180, (90, 200, 255), 0.45),
                  (W * 0.3, H * 0.35, 160, (200, 120, 255), 0.4)]
    neb = nebula_blobs(W, H, blobs, seed)
    sky = np.clip(base * 0.82 + neb * 0.55, 0, 255).astype(np.uint8)
    return sky


def build_mountains(age):
    """Chrome valley walls + floor, RGBA layer drawn once per age."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    # floor: dark chrome gradient with a bright reflection band at horizon
    floor = np.zeros((H - HORIZON, W, 4), dtype=np.uint8)
    ys = np.linspace(0, 1, H - HORIZON)
    top = np.array(age["ground"][0] + (255,), dtype=np.float32)
    bot = np.array(age["ground"][1] + (255,), dtype=np.float32)
    band = np.exp(-((ys - 0.06) ** 2) / (2 * 0.05 ** 2))  # horizon sheen
    for i in range(4):
        floor[:, :, i] = (top[i] + (bot[i] - top[i]) * ys)[:, None]
    sheen = np.array(age["rim"] + (0,), dtype=np.float32)
    for c in range(3):
        floor[:, :, c] = np.clip(
            floor[:, :, c].astype(np.float32) + band[:, None] * sheen[c] * 0.9, 0, 255)
    layer.paste(Image.fromarray(floor, "RGBA"), (0, HORIZON))
    # valley walls: left and right chrome ridges
    for side in (-1, 1):
        pts = []
        x0 = 0 if side < 0 else W
        x1 = W * 0.30 if side < 0 else W * 0.70
        pts = [(x0, HORIZON), (x1, HORIZON - 260), (x1 + side * 60, HORIZON - 180),
               (x0, HORIZON + 40)]
        # chrome fill: vertical gradient strip
        grad = vgrad([(200, 210, 235), (90, 100, 140), (30, 32, 55)],
                     h=420, w=W)
        strip = Image.fromarray(np.clip(grad, 0, 255).astype(np.uint8)).convert("RGBA")
        mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mask).polygon(pts, fill=255)
        layer.paste(strip, (0, HORIZON - 300), mask.crop((0, HORIZON - 300, W, HORIZON + 120)))
        # bright rim along the ridge crest
        crest = [(x0, HORIZON), (x1, HORIZON - 260)]
        d.line(crest, fill=age["rim"] + (220,), width=4)
    return layer


def glow_sprite(color, size=420):
    """Radial glow disc, RGBA."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2)
    a = np.clip(1 - r, 0, 1) ** 2.2
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    for c in range(3):
        arr[:, :, c] = color[c]
    arr[:, :, 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def star_field(n, seed):
    r = np.random.default_rng(seed)
    xs = r.uniform(0, W, n)
    ys = r.uniform(0, HORIZON - 40, n)
    sz = r.uniform(1.0, 3.4, n)
    ph = r.uniform(0, 2 * math.pi, n)
    return list(zip(xs, ys, sz, ph))


STARS = [star_field(a["stars"], 7 + i) for i, a in enumerate(AGES)]

SKIES = [build_sky(a) for a in AGES]
MOUNTAINS = [build_mountains(a) for a in AGES]
GLOWS = {tuple(a["sun"]): glow_sprite(a["sun"]) for a in AGES}
VIGNETTE = None


def make_vignette():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    dx = (xx - W / 2) / (W / 2)
    dy = (yy - H / 2) / (H / 2)
    v = 1 - 0.28 * np.clip(dx ** 2 + dy ** 2 - 0.55, 0, 1) ** 1.5
    return v[:, :, None].astype(np.float32)


VIGNETTE = make_vignette()


# ---------------------------------------------------------------- drawing
def draw_traveller(d, cx, base_y, s, rim, arm_raise=0.0, orb=None):
    """Hooded traveller silhouette with a coloured rim light."""
    dark = (10, 8, 18, 255)
    # rim-light copy, shifted up-left
    ox, oy = -4, -3
    cloak = [(cx - 30 * s + ox, base_y - 250 * s + oy),
             (cx + 30 * s + ox, base_y - 250 * s + oy),
             (cx + 58 * s + ox, base_y + oy),
             (cx - 58 * s + ox, base_y + oy)]
    d.polygon(cloak, fill=rim + (255,))
    d.ellipse([cx - 42 * s + ox, base_y - 318 * s + oy,
               cx + 42 * s + ox, base_y - 246 * s + oy], fill=rim + (255,))
    d.polygon([(cx - 34 * s + ox, base_y - 296 * s + oy),
               (cx + 34 * s + ox, base_y - 296 * s + oy),
               (cx + ox, base_y - 352 * s + oy)], fill=rim + (255,))
    # dark body on top
    d.polygon([(cx - 30 * s, base_y - 250 * s),
               (cx + 30 * s, base_y - 250 * s),
               (cx + 44 * s, base_y - 120 * s),
               (cx + 58 * s, base_y),
               (cx - 58 * s, base_y),
               (cx - 44 * s, base_y - 120 * s)], fill=dark)
    d.ellipse([cx - 42 * s, base_y - 318 * s,
               cx + 42 * s, base_y - 246 * s], fill=dark)
    d.polygon([(cx - 34 * s, base_y - 296 * s),
               (cx + 34 * s, base_y - 296 * s),
               (cx, base_y - 352 * s)], fill=dark)
    # face shadow: a small darker hood opening
    d.ellipse([cx - 18 * s, base_y - 312 * s,
               cx + 18 * s, base_y - 272 * s], fill=(4, 3, 8, 255))
    # arm: raised toward the sky in the final age, else resting
    sx, sy = cx + 26 * s, base_y - 235 * s
    if arm_raise > 0:
        hx = cx + 26 * s + 55 * s * arm_raise
        hy = sy - 95 * s * arm_raise
    else:
        hx, hy = cx + 34 * s, sy + 55 * s
    d.line([sx, sy, hx, hy], fill=dark, width=int(13 * s))
    d.line([sx - 3, sy - 2, hx - 3, hy - 2], fill=rim + (255,), width=3)
    if orb is not None:
        r = 16 * s
        d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=orb + (255,))


def draw_sigil(img, x, y, r, color, glow, glyph):
    """Glowing ring + geometric glyph, drawn on its own layer."""
    pad = int(r * 2.2)
    lay = Image.new("RGBA", (pad * 2, pad * 2), (0, 0, 0, 0))
    dl = ImageDraw.Draw(lay)
    c = pad
    dl.ellipse([c - r, c - r, c + r, c + r], outline=color + (255,), width=5)
    dl.ellipse([c - r * 0.72, c - r * 0.72, c + r * 0.72, c + r * 0.72],
               outline=color + (200,), width=3)
    g = glyph % 5
    k = r * 0.55
    if g == 0:  # triangle
        dl.polygon([(c, c - k), (c + k, c + k * 0.7), (c - k, c + k * 0.7)],
                   outline=color + (255,), width=4)
    elif g == 1:  # four-point star
        dl.polygon([(c, c - k), (c + k * 0.28, c - k * 0.28), (c + k, c),
                    (c + k * 0.28, c + k * 0.28), (c, c + k),
                    (c - k * 0.28, c + k * 0.28), (c - k, c),
                    (c - k * 0.28, c - k * 0.28)], outline=color + (255,), width=4)
    elif g == 2:  # circle + cross
        dl.ellipse([c - k * 0.6, c - k * 0.6, c + k * 0.6, c + k * 0.6],
                   outline=color + (255,), width=4)
        dl.line([c - k, c, c + k, c], fill=color + (255,), width=4)
        dl.line([c, c - k, c, c + k], fill=color + (255,), width=4)
    elif g == 3:  # crescent
        dl.ellipse([c - k, c - k, c + k, c + k], outline=color + (255,), width=4)
        dl.ellipse([c - k * 0.4, c - k, c + k * 1.1, c + k],
                   fill=(0, 0, 0, 0), outline=color + (255,), width=4)
    else:  # rune: vertical + two diagonals
        dl.line([c, c - k, c, c + k], fill=color + (255,), width=4)
        dl.line([c, c - k * 0.4, c + k * 0.7, c - k], fill=color + (255,), width=4)
        dl.line([c, c + k * 0.4, c + k * 0.7, c], fill=color + (255,), width=4)
    lay = lay.filter(ImageFilter.GaussianBlur(2))
    glow_lay = lay.filter(ImageFilter.GaussianBlur(int(r * 0.55)))
    img.alpha_composite(glow_lay, (int(x - pad), int(y - pad)))
    img.alpha_composite(lay, (int(x - pad), int(y - pad)))


def draw_portal(img, cx, cy, rx, ry, color, alpha):
    """Tall glowing portal ring behind the traveller."""
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    for k, wdt in ((1.00, 10), (0.86, 6), (0.70, 4)):
        d.ellipse([cx - rx * k, cy - ry * k, cx + rx * k, cy + ry * k],
                  outline=color + (255,), width=wdt)
    lay = lay.filter(ImageFilter.GaussianBlur(3))
    glow = lay.filter(ImageFilter.GaussianBlur(18))
    tmp = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    tmp.alpha_composite(glow)
    tmp.alpha_composite(lay)
    # fade whole portal by alpha
    a = tmp.split()[3].point(lambda v: int(v * alpha))
    tmp.putalpha(a)
    img.alpha_composite(tmp)


def draw_gate(img, age, t):
    """Two chrome pillars framing the valley entrance (DAWN)."""
    d = ImageDraw.Draw(img, "RGBA")
    rim = age["rim"]
    for px in (150, 570):
        d.polygon([(px - 26, 1080), (px - 20, 560), (px + 20, 560), (px + 26, 1080)],
                  fill=(70, 72, 100, 255))
        d.line([px - 20, 560, px - 26, 1080], fill=rim + (230,), width=4)
        d.ellipse([px - 34, 520, px + 34, 590], fill=rim + (255,))
        d.ellipse([px - 20, 534, px + 20, 576], fill=(255, 220, 170, 255))
    # lintel glow between pillars
    d.line([150, 560, 570, 560], fill=rim + (180,), width=5)


def draw_bridge(img, age, t):
    """Mirror bridge arc across the valley floor (NOON)."""
    d = ImageDraw.Draw(img, "RGBA")
    rim = age["rim"]
    pts = []
    for i in range(41):
        u = i / 40
        x = 60 + u * 600
        y = 1010 - math.sin(u * math.pi) * 130
        pts.append((x, y))
    d.line(pts, fill=(210, 220, 240, 255), width=14)
    d.line(pts, fill=rim + (255,), width=3)
    for u in (0.15, 0.5, 0.85):
        x = 60 + u * 600
        y = 1010 - math.sin(u * math.pi) * 130
        d.line([x, y, x, y + 90], fill=(160, 175, 200, 255), width=6)


# ---------------------------------------------------------------- frame
def age_blend(t):
    """Return (age_idx, next_idx, mix) with 1s crossfades at boundaries."""
    a = min(int(t // 15), 3)
    local = t - a * 15
    if local < 1.0 and a > 0:
        return a - 1, a, local
    if local > 14.0 and a < 3:
        return a, a + 1, local - 14.0
    return a, a, 0.0


def render_frame(fi):
    t = fi / FPS
    a, b, mix = age_blend(t)
    age = AGES[a]
    # sky: blend neighbouring ages at crossfades
    sky = SKIES[a].astype(np.float32)
    if mix:
        sky = sky * (1 - mix) + SKIES[b].astype(np.float32) * mix
    sky = np.clip(sky * VIGNETTE, 0, 255).astype(np.uint8)
    img = Image.fromarray(sky, "RGB").convert("RGBA")

    # sun / moon glow sprite
    sun = age["sun"]
    sprite = GLOWS[tuple(sun)]
    sr = age["sun_r"]
    if a == 0:  # dawn: sun rises from the horizon
        sy = HORIZON - 40 - (t / 15) * 170
        sx = W * 0.50
    elif a == 2:  # dusk: sun sinks
        sy = HORIZON - 260 + (t - 30) / 15 * 130
        sx = W * 0.30
    else:
        sx, sy = W * age["sun_xy"][0], H * age["sun_xy"][1]
    sp = sprite.resize((sr * 2, sr * 2), Image.LANCZOS)
    img.alpha_composite(sp, (int(sx - sr), int(sy - sr)))
    d = ImageDraw.Draw(img, "RGBA")
    d.ellipse([sx - sr * 0.42, sy - sr * 0.42, sx + sr * 0.42, sy + sr * 0.42],
              fill=sun + (255,))

    # stars (twinkle)
    for si in range(a + 1):
        for (x, y, s, ph) in STARS[si]:
            tw = 0.55 + 0.45 * math.sin(t * 1.7 + ph)
            al = int(255 * tw * (0.5 + 0.2 * si))
            d.ellipse([x - s, y - s, x + s, y + s], fill=(255, 255, 255, al))
            if s > 2.4:
                d.line([x - s * 2.4, y, x + s * 2.4, y], fill=(255, 255, 255, al // 2), width=1)
                d.line([x, y - s * 2.4, x, y + s * 2.4], fill=(255, 255, 255, al // 2), width=1)

    # mountains + floor (blend at crossfades)
    if mix:
        m = Image.blend(MOUNTAINS[a], MOUNTAINS[b], mix)
    else:
        m = MOUNTAINS[a]
    img.alpha_composite(m)
    d = ImageDraw.Draw(img, "RGBA")

    # mist bands drifting near the horizon (soft, blurred layer)
    mist_lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dm = ImageDraw.Draw(mist_lay)
    for k in range(3):
        my = HORIZON - 60 + k * 55
        mx = ((t * (12 + k * 7)) % (W + 500)) - 250
        dm.ellipse([mx, my, mx + 480, my + 30],
                   fill=age["mist"] + (34,))
        dm.ellipse([mx - 500, my + 12, mx - 20, my + 42],
                   fill=age["mist"] + (26,))
    img.alpha_composite(mist_lay.filter(ImageFilter.GaussianBlur(14)))

    # age set pieces
    if a == 0:
        draw_gate(img, age, t)
    elif a == 1:
        draw_bridge(img, age, t)
    elif a == 3:
        pa = min(1.0, (t - 45) / 4)
        draw_portal(img, W // 2, 700, 150, 260, (140, 220, 255), pa * 0.9)
        draw_portal(img, W // 2, 700, 150, 260, (200, 140, 255), pa * 0.35)

    # sigils: on the ground, ignite in dusk, rise in star-rise
    for i in range(5):
        col = SIGIL_COLORS[i]
        ign = IGNITE_T[i]
        if t < ign - 0.5:
            glow = 0.10  # dormant: faint ring
            sx, sy = SIGIL_X[i], SIGIL_Y + (i % 2) * 30
            draw_sigil(img, sx, sy, 34, col, glow, i)
            continue
        lit = min(1.0, (t - ign) / 1.5)
        if t < 45:
            pulse = 0.75 + 0.25 * math.sin(t * 3 + i)
            sx, sy = SIGIL_X[i], SIGIL_Y + (i % 2) * 30
            r = 34 + 10 * lit * pulse
            draw_sigil(img, sx, sy, r, col, lit * pulse, i)
        else:
            # rise into the sky toward constellation points
            u = min(1.0, (t - 45) / 9)
            ease = u * u * (3 - 2 * u)
            tx = [270, 360, 450, 300, 420][i]
            ty = [330, 200, 330, 520, 520][i]
            sx = SIGIL_X[i] + (tx - SIGIL_X[i]) * ease
            sy = (SIGIL_Y + (i % 2) * 30) + (ty - (SIGIL_Y + (i % 2) * 30)) * ease
            r = 34 - 10 * ease
            draw_sigil(img, sx, sy, r, col, 1.0, i)

    # constellation lines (late star-rise): traveller-shaped figure
    if t > 52:
        ca = min(1.0, (t - 52) / 3)
        head, ls, rs, lb, rb = (360, 200), (270, 330), (450, 330), (300, 520), (420, 520)
        d = ImageDraw.Draw(img, "RGBA")
        for p, q in [(head, ls), (head, rs), (ls, rs), (ls, lb), (rs, rb), (lb, rb)]:
            d.line([p, q], fill=(200, 230, 255, int(200 * ca)), width=3)

    # traveller: walks slowly, bobs; raises arm in the final age
    bob = math.sin(t * 2.2) * 5
    if a == 0:
        cx = 300 + (t / 15) * 60
    elif a == 1:
        cx = 360 + math.sin(t * 0.5) * 12
    elif a == 2:
        cx = 360 + (t - 30) / 15 * 30
    else:
        cx = 390
    arm = max(0.0, min(1.0, (t - 48) / 4))
    orb = (180, 240, 255) if t > 52 else None
    draw_traveller(d, cx, 1120 + bob, 1.12, age["rim"], arm_raise=arm, orb=orb)

    # gentle zoom within each age for a living frame
    z = 1.0 + 0.05 * ((t % 15) / 15)
    if z > 1.001:
        zw, zh = int(W / z), int(H / z)
        x0, y0 = (W - zw) // 2, (H - zh) // 2
        img = img.crop((x0, y0, x0 + zw, y0 + zh)).resize((W, H), Image.LANCZOS)

    return img.convert("RGB")


# ---------------------------------------------------------------- audio
def render_audio():
    sr = 44100
    n = sr * DUR
    tt = np.arange(n) / sr
    out = np.zeros(n, dtype=np.float32)
    # dreamy pad: Am9 - Fmaj7 - Cmaj7 - G6, 15s each
    chords = [
        [110.0, 164.81, 220.0, 246.94, 329.63],   # Am9
        [87.31, 174.61, 220.0, 261.63, 329.63],   # Fmaj7
        [130.81, 164.81, 196.0, 246.94, 329.63],  # Cmaj7
        [98.0, 146.83, 196.0, 246.94, 329.63],    # G6
    ]
    for ci, freqs in enumerate(chords):
        seg = np.zeros(n, dtype=np.float32)
        for f in freqs:
            for det in (-1, 1):
                ff = f * (1 + det * 0.0015)
                seg += np.sin(2 * np.pi * ff * tt) * 0.5
                seg += np.sin(2 * np.pi * ff * 2 * tt) * 0.08
        # slow attack/release envelope over the 15s chord
        env = np.minimum(np.clip((tt - ci * 15) / 4, 0, 1),
                         np.clip(((ci + 1) * 15 - tt) / 4, 0, 1))
        env = np.clip(env, 0, 1) ** 1.5
        out += seg * env * 0.11
    # soft pentatonic arpeggio, one note every 0.75s
    scale = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0]
    rng_a = np.random.default_rng(42)
    for k in range(80):
        t0 = k * 0.75 + 0.1
        f = scale[rng_a.integers(0, len(scale))]
        idx = np.arange(int(0.9 * sr)) / sr
        note = np.sin(2 * np.pi * f * idx) * np.exp(-idx * 3.2)
        s = int(t0 * sr)
        e = min(n, s + len(note))
        out[s:e] += note[:e - s] * 0.16
    # shimmer: slow tremolo on a high sine bed
    out += np.sin(2 * np.pi * 1760 * tt) * 0.012 * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * tt))
    out = np.clip(out / max(1.0, np.max(np.abs(out)) * 1.05), -0.95, 0.95)
    stereo = np.stack([out, out * 0.92], axis=1)
    pcm = (stereo * 32767).astype(np.int16)
    with wave.open(AUDIO_PATH, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    print("audio:", AUDIO_PATH)


def main():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    render_audio()
    for fi in range(NFRAMES):
        img = render_frame(fi)
        img.save(os.path.join(FRAMES_DIR, "f%04d.png" % fi))
        if fi % 100 == 0:
            print("frame", fi, "/", NFRAMES)
    print("frames done:", NFRAMES)


if __name__ == "__main__":
    main()
