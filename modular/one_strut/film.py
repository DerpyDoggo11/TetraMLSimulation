"""film.py <log.pkl> <out.mp4> <title> <speed> <cup|box>"""
import sys, pickle, imageio, os; os.environ["MUJOCO_GL"] = "glfw"; import numpy as np, mujoco; from PIL import Image, ImageDraw, ImageFont
src, out, title, speed, kind = sys.argv[1:6]; speed = float(speed); m, log = pickle.load(open(src, "rb")); d = mujoco.MjData(m); dt = .08; W, H = (640, 720) if kind == "cup" else (1280, 720); ren = mujoco.Renderer(m, H, W); f1, f2 = ImageFont.truetype("arialbd.ttf", 24), ImageFont.truetype("arial.ttf", 20); cam = mujoco.MjvCamera()
vid = imageio.get_writer(out, fps=30, codec="libx264", quality=8, output_params=["-movflags", "+faststart"]); ob = m.body(kind).id; fr = list(np.arange(0, len(log)-1, speed/30/dt))+[len(log)-1]*30; keep = [int(len(fr)*u) for u in (.12, .42, .7, .97)]; shots = []
def view(at, dist, az, el): cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = at, dist, az, el; ren.update_scene(d, cam); return Image.fromarray(ren.render())
for z, k in enumerate(fr):
    i = int(k); q0, q1 = log[i][0].astype(float), log[min(i+1, len(log)-1)][0]; d.qpos[:] = q0+(q1-q0)*(k-i); mujoco.mj_normalizeQuat(m, d.qpos); mujoco.mj_forward(m, d); im = Image.new("RGB", (1280, 720)); p = d.xpos[ob]
    if kind == "cup": im.paste(view([.12, 0, .62], 2.5, 125, -12), (0, 0)); im.paste(view([p[0], p[1], .87], .95, 150, -14), (640, 0))
    else: im.paste(view([.28, 0, .36], 2.1, 128, -16), (0, 0))
    dr = ImageDraw.Draw(im); dr.rectangle([0, 0, 1280, 40], fill=(20, 22, 27)); dr.text((14, 7), title, font=f1, fill=(240, 240, 240)); dr.rectangle([0, 682, 1280, 720], fill=(20, 22, 27)); dr.text((14, 689), log[i][1], font=f2, fill=(255, 205, 120)); t = i*dt; dr.text((980, 689), f"real time {int(t)//60}:{int(t)%60:02d}   (video {speed:g}x)", font=f2, fill=(200, 205, 215))
    if kind == "cup": dr.line([640, 40, 640, 682], fill=(20, 22, 27), width=3)
    vid.append_data(np.asarray(im))
    if z in keep: shots.append(im.resize((640, 360)))
vid.close(); s = Image.new("RGB", (640*len(shots), 360)); [s.paste(x, (640*i, 0)) for i, x in enumerate(shots)]; s.save(f"shot_{kind}.png")
