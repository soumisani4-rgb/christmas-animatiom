"""Your picture glowing in a window - ONE file, nothing else needed.
Put myfile.png and video.mp4 in the same folder, then run:  python glow.py
Needs: numpy, scipy, pillow, ffmpeg.
"""
import time, subprocess
import tkinter as tk
import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy import ndimage

PIC, VID = "myfile.png", "video.mp4"      # your picture and the music video
LEN, NB = 30.0, 88
W, SH = 960, 540                          # window size

L = np.asarray(Image.open(PIC).convert("RGB").resize((1672, 941)), np.float32)
IH, IW = L.shape[:2]
YY, XX = np.mgrid[0:IH, 0:IW].astype(np.float32)
CW = IW                                   # whole picture, no cropping

def smooth(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)

def blob(x, y, rx, ry):
    return np.exp(-(((XX - x) / rx) ** 2 + ((YY - y) / ry) ** 2))

# ---------- masks ----------
FIRE = np.clip(blob(300, 575, 100, 95) * 2.2 - .25, 0, 1)
WIN = ((XX > 1008) & (XX < 1495) & (YY > 115) & (YY < 515) &
       (L[..., 2] > L[..., 0] + 15)).astype(np.float32)
DARK = L * np.array([.06, .08, .14], np.float32)
DARK += WIN[..., None] * L * np.array([.22, .28, .38], np.float32)
DIST = np.hypot(XX - 310, YY - 560)       # distance from the hearth
STAR = np.clip(blob(789, 135, 45, 45) * 1.8, 0, 1)

def find_bulbs():
    """Brightest warm dots inside the tree, ordered bottom to top."""
    lum = ndimage.gaussian_filter(L[..., 0] + L[..., 1], 1.5)
    half = np.clip((YY - 150) * .38, 0, 165)
    tree = (np.abs(XX - 785) < half) & (YY > 170) & (YY < 590)
    peaks = (lum == ndimage.maximum_filter(lum, 15)) & tree
    ys, xs = np.nonzero(peaks)
    pick = np.argsort(-lum[ys, xs])[:NB]
    pts = np.stack([xs[pick], ys[pick]], 1)
    band = (600 - pts[:, 1]) // 55
    key = band * 1000 + np.where(band % 2, -1, 1) * (pts[:, 0] - 785)
    return pts[np.argsort(key)]

BULBS = find_bulbs()
R = 34
gy, gx = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
STAMP = np.exp(-(gx ** 2 + gy ** 2) / 260)

# ---------- music ----------
def onsets():
    """Note start times, found from jumps in the soundtrack's spectrum."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", VID, "-ac", "1",
                          "-ar", "22050", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(a, 1024)[::256]
    mag = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(1024))))
    flux = np.maximum(np.diff(mag, axis=0), 0).sum(1)
    thr = ndimage.median_filter(flux, 40) * 1.5 + flux.std() * .4
    hit = (flux == ndimage.maximum_filter(flux, 13)) & (flux > thr)
    return (np.nonzero(hit)[0] + 1) * 256 / 22050

NOTES = onsets()
RUN = NOTES[(NOTES > 2) & (NOTES < 10)]
if len(RUN) < 8:
    RUN = np.arange(2, 10, .25)

def levels(t):
    """How many bulbs, how much star, fire and room light at time t."""
    n = np.interp(t, np.r_[2, RUN, 10.2], np.linspace(0, NB, len(RUN) + 2))
    n *= 1 - smooth(22, 27, t)
    fire = smooth(10.8, 11.6, t) * (1 - smooth(23, 28.3, t))
    fire += .5 * np.exp(-((t - 11.6) / .5) ** 2)
    star = smooth(10.2, 10.6, t) * (1 - smooth(27, 28.5, t))
    return int(round(n)), float(fire), float(star)

# ---------- effects ----------
rng = np.random.default_rng(7)
FLAKES = rng.random((230, 4))

def bulbs(n, t):
    """Light map around every lit bulb, with a gentle twinkle."""
    m = np.zeros((IH, IW), np.float32)
    for i, (x, y) in enumerate(BULBS[:n]):
        tw = .85 + .25 * np.sin(5 * t + i * 2.4)
        m[y - R:y + R + 1, x - R:x + R + 1] += STAMP * tw
    return np.clip(m, 0, 1)

def flames(img, t, power):
    """Make the fire dance by bending the pixels sideways and up."""
    y0, y1, x0, x1 = 420, 690, 170, 440
    yy, xx = YY[y0:y1, x0:x1], XX[y0:y1, x0:x1]
    m = FIRE[y0:y1, x0:x1]
    dx = 5 * np.sin(yy / 13 + t * 11) + 3 * np.sin(yy / 7 + xx / 19 + t * 17)
    dy = 7 * np.sin(xx / 15 + t * 9) * np.sin(yy / 23 + t * 13)
    at = [yy + dy * m, xx + dx * m]
    for c in range(3):
        warp = ndimage.map_coordinates(img[..., c], at, order=1)
        gain = 1 + m * (.12 * np.sin(t * 14) + .35 * max(power - 1, 0))
        img[y0:y1, x0:x1, c] = warp * gain

def snow(img, t):
    """Flakes falling, visible only through the window glass."""
    layer = Image.new("L", (IW, IH), 0)
    d = ImageDraw.Draw(layer)
    for a, b, s, p in FLAKES:
        x = 1005 + a * 495 + 9 * np.sin(t * 1.3 + p * 6.3)
        y = 110 + (b * 410 + t * (25 + 45 * s)) % 410
        r = 1 + 2.2 * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=int(130 + 120 * s))
    a = (np.asarray(layer, np.float32) / 255 * WIN)[..., None]
    img += a * (np.array([235, 242, 255], np.float32) - img)

def steam(img, t, light):
    """Little puffs rising from the cocoa mug."""
    for i in range(7):
        age = (t * .45 + i / 7) % 1
        x, y = 1615 + 9 * np.sin(age * 7 + i), 578 - 75 * age
        x0, y0 = int(x) - 30, int(y) - 30
        r = 5 + 11 * age
        m = np.exp(-(((XX[y0:y0+60, x0:x0+60] - x) / r) ** 2 +
                     ((YY[y0:y0+60, x0:x0+60] - y) / r) ** 2))
        img[y0:y0+60, x0:x0+60] += (m * 70 * (1 - age) * light)[..., None]

def spark(img, t, n):
    """The wandering spark that switches the bulbs on."""
    if not .4 < t < 10.6:
        return
    path_t = [.4, 2, *np.linspace(2.3, 10.2, NB), 10.6]
    px = [550, BULBS[0][0], *BULBS[:, 0], 789]
    py = [610, BULBS[0][1], *BULBS[:, 1], 135]
    for k in range(9):
        s = t - k * .035
        if n and t > 2:
            s_i = max(n - 1 - k * .5, 0)
            x = np.interp(s_i, range(NB), BULBS[:, 0])
            y = np.interp(s_i, range(NB), BULBS[:, 1])
        else:
            x, y = np.interp(s, path_t, px), np.interp(s, path_t, py)
        x0, y0 = int(x), int(y)
        glow = STAMP ** (3 + k) * (1 - k / 10) * 230
        img[y0-R:y0+R+1, x0-R:x0+R+1] += glow[..., None] * np.array([1, .85, .5])

def camera(t):
    """No camera movement: the whole picture stays in view."""
    return 0

def scene(t):
    """Put the whole room together for one moment."""
    n, fire, star = levels(t)
    wave = smooth(-150, 150, (t - 10.9) * 1000 - DIST)
    room = wave * min(fire, 1)
    glow = bulbs(n, t)
    lamp = .55 * blob(548, 610, 130, 110) * smooth(.3, 1.2, t) * (1 - smooth(27, 28.5, t))
    light = room + glow * .95 + STAR * star + lamp + blob(785, 400, 330, 330) * n / NB * .35
    img = DARK + (L - DARK) * np.clip(light, 0, 1)[..., None]
    img *= (1 - FIRE * (1 - min(fire, 1)) * .85)[..., None]
    img += glow[..., None] * np.array([30, 20, 5], np.float32) * (1 - .6 * min(fire, 1))
    if fire > .02:
        flames(img, t, fire)
        img *= 1 + .05 * fire * np.sin(t * 9) * np.sin(t * 23)
    snow(img, t)
    steam(img, t, min(fire, 1))
    spark(img, t, n)
    x = camera(t)
    part = np.clip(img[:, x:x + CW], 0, 255).astype(np.uint8)
    return Image.fromarray(part).resize((W, SH), Image.LANCZOS), n, fire

# ---------- the window ----------
FPS = 10
total = int(LEN * FPS)
frames = []
for i in range(total):
    frames.append(scene(i / FPS)[0])
    print(f"\rGetting ready... {100 * (i + 1) // total}%", end="", flush=True)

window = tk.Tk()
window.title("Merry Christmas")
screen = tk.Label(window, bd=0)
screen.pack()
player, start, last_loop = None, time.time(), -1

def stop_music():
    if player and player.poll() is None:
        player.kill()

def show():
    global player, last_loop
    passed = time.time() - start
    loop = int(passed // LEN)
    if loop != last_loop:                 # restart the music on each repeat
        last_loop = loop
        stop_music()
        player = subprocess.Popen(
            ["ffplay", "-vn", "-nodisp", "-autoexit", "-loglevel", "quiet", VID])
    photo = ImageTk.PhotoImage(frames[int(passed * FPS) % total])
    screen.config(image=photo)
    screen.image = photo
    window.after(30, show)

def close():
    stop_music()
    window.destroy()

window.protocol("WM_DELETE_WINDOW", close)
show()
window.mainloop()