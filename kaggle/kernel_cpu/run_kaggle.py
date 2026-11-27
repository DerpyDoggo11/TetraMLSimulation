"""Kaggle entry point, pushed by `kaggle kernels push -p kaggle/kernel`. Edit ARGS to choose the job."""
import glob
import os
import shutil
import subprocess
import sys

ARGS = "--diagnose"   # e.g. "--smoke" or "--nodes 9 --steps 20000000 --out run9"

os.chdir("/kaggle/working")
os.environ["MUJOCO_GL"] = "egl"
log = open("log.txt", "w")


def sh(cmd):
    print(">>", cmd, flush=True)
    log.write(f">> {cmd}\n")
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    return p.wait()


GPU = shutil.which("nvidia-smi") is not None
jax_pkg = '"jax[cuda13]<0.12"' if GPU else '"jax<0.12"'   # brax 0.14 breaks on jax 0.12
sh(f'pip install -q -U {jax_pkg} mujoco mujoco-mjx brax "imageio[ffmpeg]" 2>&1 | tail -3')
for f in ("tetrasnake.py", "snake_rl.py"):
    shutil.copy(glob.glob(f"/kaggle/input/**/{f}", recursive=True)[0], f)
sh(("nvidia-smi -L; " if GPU else "") + "python -c 'import jax, mujoco, brax; print(jax.devices(), jax.__version__, mujoco.__version__, brax.__version__)'")
rc = sh(f"python snake_rl.py {ARGS}")
print("EXIT", rc)
log.write(f"EXIT {rc}\n")
sys.exit(rc)
