"""Shared helper: times each line and writes o/<eng>/meta.json."""
import json, os, time, soundfile as sf
class Rec:
    def __init__(self, eng, model, license, note=""):
        self.eng = eng; self.d = f"o/{eng}"; os.makedirs(self.d, exist_ok=True)
        self.meta = {"engine": eng, "model": model, "license": license, "note": note, "lines": [], "threads": os.cpu_count()}
        self.t0 = time.time()
    def loaded(self):
        self.meta["load_s"] = round(time.time() - self.t0, 1); print(self.eng, "loaded in", self.meta["load_s"], "s", flush=True)
    def line(self, i, fn):
        t = time.time(); audio, sr = fn(); dt = time.time() - t
        p = f"{self.d}/line{i:02d}.wav"; sf.write(p, audio, sr)
        dur = len(audio) / sr
        self.meta["lines"].append({"i": i, "synth_s": round(dt, 2), "audio_s": round(dur, 2), "rtf": round(dt / max(dur, 1e-3), 3)})
        print(self.eng, i, f"{dt:.1f}s for {dur:.1f}s audio", flush=True)
    def done(self):
        L = self.meta["lines"]
        self.meta["rtf"] = round(sum(x["synth_s"] for x in L) / max(1e-3, sum(x["audio_s"] for x in L)), 3)
        json.dump(self.meta, open(f"{self.d}/meta.json", "w"), indent=1); print(json.dumps(self.meta))
