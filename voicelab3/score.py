import glob, json, os, re, subprocess, torch, librosa, numpy as np
from faster_whisper import WhisperModel
C = json.load(open("voicelab3/lines.json"))
pred = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
w = WhisperModel("small", device="cpu", compute_type="int8")
norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()
def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = [[i + j if i * j == 0 else 0 for j in range(len(h) + 1)] for i in range(len(r) + 1)]
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + (r[i-1] != h[j-1]))
    return round(d[-1][-1] / max(1, len(r)), 3)
res = {}
for d in sorted(glob.glob("o/*/")):
    eng = d.strip("/").split("/")[-1]
    files = sorted(glob.glob(d + "line*.wav"))
    if not files: continue
    meta = json.load(open(d + "meta.json")) if os.path.exists(d + "meta.json") else {}
    sc, ws, heard = [], [], []
    for k, f in enumerate(files):
        y, sr = librosa.load(f, sr=16000)
        sc.append(round(float(pred(torch.from_numpy(y).unsqueeze(0), 16000).item()), 3))
        segs, _ = w.transcribe(f, language="en", beam_size=5)
        hyp = " ".join(s.text.strip() for s in segs); heard.append(hyp)
        ws.append(wer(C["lines"][int(os.path.basename(f)[4:6])][1], hyp))
    os.makedirs(f"voicelab3/{eng}", exist_ok=True)
    for f in files: subprocess.run(["cp", f, f"voicelab3/{eng}/"], check=True)
    lst = "\n".join(f"file '{os.path.abspath(f)}'" for f in files); open("/tmp/l.txt", "w").write(lst)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", "/tmp/l.txt", "-af", "apad=pad_dur=0.4,aresample=24000",
                    "-ac", "1", "-b:a", "128k", f"voicelab3/{eng}/all_lines.mp3"], check=False)
    res[eng] = {"utmos_mean": round(float(np.mean(sc)), 3), "utmos_lines": sc, "wer_mean": round(float(np.mean(ws)), 3), "wer_lines": ws,
                "heard": heard, "rtf_compute_s_per_audio_s": meta.get("rtf"), "load_s": meta.get("load_s"),
                "model": meta.get("model"), "license": meta.get("license"), "note": meta.get("note"), "timing": meta.get("lines")}
res = dict(sorted(res.items(), key=lambda kv: -kv[1]["utmos_mean"]))
prev = "voicelab3/results.json"
if os.path.exists(prev):
    old = json.load(open(prev)); old.update(res); res = dict(sorted(old.items(), key=lambda kv: -kv[1]["utmos_mean"]))
json.dump(res, open(prev, "w"), indent=1)
print(json.dumps({k: (v["utmos_mean"], v["wer_mean"], v["rtf_compute_s_per_audio_s"]) for k, v in res.items()}, indent=1))
