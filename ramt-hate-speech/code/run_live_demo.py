"""Start the RAMT live demo on Kaggle/Colab with a public link (real model, no fake numbers).

Kaggle notebook (Settings -> Internet ON, GPU optional). In one cell:

    !git clone -q https://github.com/veenashanmukh/internship
    %cd internship/ramt-hate-speech/code
    !pip -q install flask
    !python run_live_demo.py --run /kaggle/working/runs/main/M1_RAMT/seed42 --splits /kaggle/input/datasets/veenasb/tox-splits-v1/splits

--run must hold best.pt, config.json, thresholds.json (an M1/M2/M3 run trained with save_ckpt=True).
The public https://....trycloudflare.com link is printed below; keep the cell running while you demo.
"""
import argparse, os, re, subprocess, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True); ap.add_argument("--splits"); ap.add_argument("--port", type=int, default=5000)
a = ap.parse_args()
for f in ("best.pt", "config.json", "thresholds.json"):
    if not os.path.exists(os.path.join(a.run, f)):
        sys.exit(f"Missing {f} in {a.run}. Use a run folder trained with save_ckpt=True (M1/M2/M3).")

here = os.path.dirname(os.path.abspath(__file__))
cmd = [sys.executable, "app.py", "--run", a.run, "--port", str(a.port)] + (["--splits", a.splits] if a.splits else [])
srv = subprocess.Popen(cmd, cwd=here)
for _ in range(180):                                   # wait until Flask answers (model load takes a while)
    try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/", timeout=2); break
    except Exception:
        if srv.poll() is not None: sys.exit("app.py exited - see the error above.")
        time.sleep(2)

bin_ = "/tmp/cloudflared"
if not os.path.exists(bin_):
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", bin_)
    os.chmod(bin_, 0o755)
tun = subprocess.Popen([bin_, "tunnel", "--url", f"http://127.0.0.1:{a.port}", "--no-autoupdate"],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in tun.stdout:
    m = re.search(r"https://[-a-z0-9]+\.trycloudflare\.com", line)
    if m:
        print("\n==== LIVE DEMO LINK:", m.group(0), "====\n", flush=True); break
try: srv.wait()
except KeyboardInterrupt: pass
finally: tun.terminate(); srv.terminate()
