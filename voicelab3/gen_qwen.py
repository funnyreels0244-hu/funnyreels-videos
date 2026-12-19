import json, os, sys, torch, numpy as np
sys.path.insert(0, "voicelab3"); from timing import Rec
torch.set_num_threads(os.cpu_count())
from qwen_tts import Qwen3TTSModel
C = json.load(open("voicelab3/lines.json"))
mid = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
dt = torch.bfloat16 if os.environ.get("QWEN_DTYPE") == "bf16" else torch.float32
r = Rec(os.environ.get("ENG", "qwen3_vd17"), mid, "Apache-2.0", "voice + accent + emotion from a text description per line")
m = Qwen3TTSModel.from_pretrained(mid, device_map="cpu", dtype=dt); r.loaded()
for i, (who, text) in enumerate(C["lines"]):
    def f():
        torch.manual_seed(7)
        wavs, sr = m.generate_voice_design(text=text, language="English", instruct=C["design"][who])
        return np.asarray(wavs[0], dtype=np.float32), sr
    r.line(i, f)
r.done()
