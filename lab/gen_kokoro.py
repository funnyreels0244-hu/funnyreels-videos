import json, os, soundfile as sf, numpy as np
from kokoro import KPipeline
L = json.load(open("lab/lines.json")); os.makedirs("o/kokoro", exist_ok=True)
pa = KPipeline(lang_code="a"); pb = KPipeline(lang_code="b")
voice = {"se": (pa, "af_heart"), "tr": (pb, "bf_emma"), "un": (pb, "bm_george")}
for i, (who, text) in enumerate(L):
    p, v = voice[who]
    a = np.concatenate([au for _, _, au in p(text, voice=v, speed=1.05)])
    sf.write(f"o/kokoro/line{i:02d}.wav", a, 24000)
print("kokoro done")
