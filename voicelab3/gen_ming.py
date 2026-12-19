import json, os, sys, torch
here = os.path.abspath("voicelab3"); sys.path.insert(0, here); from timing import Rec
torch.set_num_threads(os.cpu_count())
C = json.load(open(os.path.join(here, "lines.json")))
os.chdir("/tmp/ming"); sys.path.insert(0, "/tmp/ming")
from ming_tts import MingTTS
r = Rec("ming3_05b", "inclusionAI/Ming-3.0-tts-0.5b", "MIT", "voice design from a text description per line")
r.d = os.path.join(os.environ["GITHUB_WORKSPACE"], "o", "ming3_05b"); os.makedirs(r.d, exist_ok=True)
m = MingTTS("inclusionAI/Ming-3.0-tts-0.5b", device="cpu", text_normalization=False); r.loaded()
for i, (who, text) in enumerate(C["lines"]):
    def f():
        torch.manual_seed(7)
        w = m.synthesize(task="VOICE_DESIGN", text=text, controls={"style": C["design"][who]}, use_zero_spk_emb=True)
        return w.squeeze(0).float().cpu().numpy(), m.sample_rate
    r.line(i, f)
r.done()
