import glob, json, os, torch, librosa, numpy as np, subprocess
pred = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
res = {}
for d in sorted(glob.glob("o/*/")):
    eng = d.strip("/").split("/")[-1]; sc = []
    files = sorted(glob.glob(d + "line*.wav"))
    for f in files:
        y, sr = librosa.load(f, sr=16000)
        sc.append(round(float(pred(torch.from_numpy(y).unsqueeze(0), 16000).item()), 3))
    res[eng] = {"mean": round(float(np.mean(sc)), 3), "lines": sc}
    # one listenable file per engine: all lines with short gaps
    lst = "\n".join(f"file '{os.path.abspath(f)}'" for f in files)
    open("/tmp/l.txt", "w").write(lst)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "/tmp/l.txt", "-af", "apad=pad_dur=0.25,aresample=24000",
                    "-ac", "1", "-b:a", "96k", f"lab/out/{eng}.mp3"], check=False)
json.dump(res, open("lab/out/scores.json", "w"), indent=1)
print(json.dumps({k: v["mean"] for k, v in res.items()}, indent=1))
