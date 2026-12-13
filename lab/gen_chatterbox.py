import json, os, sys, torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS
L = json.load(open("lab/lines.json")); tag = sys.argv[1]; ex = float(sys.argv[2]); cfg = float(sys.argv[3])
os.makedirs(f"o/{tag}", exist_ok=True)
m = ChatterboxTTS.from_pretrained(device="cpu")
for i, (who, text) in enumerate(L):
    torch.manual_seed(7 + i)
    w = m.generate(text, exaggeration=ex, cfg_weight=cfg)
    ta.save(f"o/{tag}/line{i:02d}.wav", w, m.sr)
    print(tag, i, flush=True)
