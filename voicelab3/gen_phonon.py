import json, sys, numpy as np, ptts
sys.path.insert(0, "voicelab3"); from timing import Rec
C = json.load(open("voicelab3/lines.json"))
r = Rec("phonon", "Phonon 31M (ptts, current engine)", "Apache-2.0")
tts = ptts.TTS(lang="en"); r.loaded()
for i, (who, text) in enumerate(C["lines"]):
    r.line(i, lambda: (tts.synth(text, voice=C["phonon"][who], seed=4242).astype(np.float32), tts.sample_rate))
r.done()
