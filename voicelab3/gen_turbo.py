import json, os, sys, torch
sys.path.insert(0, "voicelab3"); from timing import Rec
torch.set_num_threads(os.cpu_count())
from chatterbox.tts_turbo import ChatterboxTurboTTS
C = json.load(open("voicelab3/lines.json"))
r = Rec("chatterbox_turbo", "ResembleAI/chatterbox-turbo (built-in voice)", "MIT", "one built-in voice; other voices need a 5s+ reference clip")
m = ChatterboxTurboTTS.from_pretrained(device="cpu"); r.loaded()
for i, (who, text) in enumerate(C["lines"]):
    def f():
        torch.manual_seed(7)
        return m.generate(text).squeeze(0).cpu().numpy(), m.sr
    r.line(i, f)
r.done()
