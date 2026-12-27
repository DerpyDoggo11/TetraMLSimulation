"""Film one pick: whole robot on the left, close-up of the hand on the right."""
import sys, imageio; from PIL import Image, ImageDraw, ImageFont; import sim; from sim import *
hand, out, title, speed = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); src = open(sim.__file__).read()
ok, w, info = pick(hand, verbose=False); print(hand, ok, info); m, log = w.m, w.log; d = mujoco.MjData(m); A, B, H = 640, 640, 720; dt = info["time"]/len(log)
ren = mujoco.Renderer(m, H, A); f1, f2 = ImageFont.truetype("arialbd.ttf", 24), ImageFont.truetype("arial.ttf", 20); cam = mujoco.MjvCamera(); vid = imageio.get_writer(out, fps=30, codec="libx264", quality=8, macro_block_size=16, output_params=["-movflags", "+faststart"]); cup = m.body("cup").id
idx = list(np.arange(0, len(log)-1, speed/30/dt)); frames = idx+[len(log)-1]*30
for z, k in enumerate(frames):
    i = int(k); u = k-i; q0 = log[i][0]; q1 = log[min(i+1, len(log)-1)][0]; d.qpos[:] = q0+(q1-q0)*u; mujoco.mj_normalizeQuat(m, d.qpos); mujoco.mj_forward(m, d); im = Image.new("RGB", (A+B, H))
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [.12, 0, .62], 2.55, 125, -12; ren.update_scene(d, cam); im.paste(Image.fromarray(ren.render()), (0, 0))
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [d.xpos[cup][0], d.xpos[cup][1], .86], .75, 150, -14; ren.update_scene(d, cam); im.paste(Image.fromarray(ren.render()), (A, 0))
    dr = ImageDraw.Draw(im); dr.rectangle([0, 0, A+B, 40], fill=(20, 22, 27)); dr.text((14, 7), title, font=f1, fill=(240, 240, 240)); dr.rectangle([0, H-38, A+B, H], fill=(20, 22, 27)); dr.text((14, H-31), log[i][1], font=f2, fill=(255, 205, 120)); dr.text((A+B-300, H-31), f"real time {i*dt:4.1f} s   (video {speed:g}x)", font=f2, fill=(200, 205, 215)); dr.line([A, 40, A, H-38], fill=(20, 22, 27), width=3); vid.append_data(np.asarray(im))
    if z in (10, len(frames)//2, len(frames)-5): im.save(out.replace(".mp4", f"_{z}.png").replace("Desktop/truss-runs/table-pick", ".cache/tetra-hand"))
vid.close()
