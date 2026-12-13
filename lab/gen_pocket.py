import json, os, sys, scipy.io.wavfile as wf
from pocket_tts import TTSModel
L = json.load(open("lab/lines.json")); tag = sys.argv[1]; cast = json.loads(sys.argv[2])
os.makedirs(f"o/{tag}", exist_ok=True)
m = TTSModel.load_model()
st = {k: m.get_state_for_audio_prompt(v) for k, v in cast.items()}
for i, (who, text) in enumerate(L):
    a = m.generate_audio(st[who], text)
    wf.write(f"o/{tag}/line{i:02d}.wav", m.sample_rate, a.numpy())
    print(tag, i, flush=True)
