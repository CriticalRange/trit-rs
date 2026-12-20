"""EmbeddingGemma 2: small offline eval (text / image / audio) for the original and any quantized variant.

    python converter/eg2/eval.py --make        # build test media in data/eg2 (needs Windows SAPI for speech)
    python converter/eg2/eval.py               # baseline; saves runs/eg2/ref.pt

Metrics per modality: R@1 / MRR of text query -> item, and mean cosine to the original model's embeddings.
"""
import argparse
import os
import subprocess
import time
import wave

import numpy as np
import torch
try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:          # image sets are skipped without pillow
    Image = None

MODEL, DATA, OUT = "models/embeddinggemma-2", "data/eg2", "runs/eg2"
QP, DP = "task: search result | query: ", "title: none | text: "

# (query, document)
PAIRS = [l.split("|") for l in """how do plants make food|Photosynthesis turns sunlight, water and carbon dioxide into sugar in the leaves.
why is the sky blue|Air molecules scatter short wavelengths of sunlight much more than long ones.
how to boil an egg|Place the egg in boiling water for about nine minutes, then cool it.
what causes tides|The gravity of the Moon pulls the oceans and raises the water level twice a day.
capital of Japan|Tokyo is the largest city in Japan and its seat of government.
how vaccines work|A vaccine trains the immune system to recognise a germ before infection.
fix a flat bicycle tyre|Remove the wheel, find the hole in the inner tube and glue a patch over it.
what is inflation|A general rise in prices reduces how much each unit of money can buy.
who painted the Mona Lisa|Leonardo da Vinci painted the portrait in the early sixteenth century.
how do airplanes fly|Wings deflect air downward and pressure differences create lift.
symptoms of dehydration|Thirst, dark urine, headache and dizziness show the body lacks water.
how to make bread rise|Yeast ferments sugars and releases gas that expands the dough.
what is a black hole|A region of space where gravity is so strong that not even light escapes.
learn to play guitar|Beginners should practise basic chords and strumming for a few minutes daily.
why do leaves change colour in autumn|Chlorophyll breaks down and reveals yellow and orange pigments.
how does a refrigerator work|A compressor circulates a fluid that absorbs heat inside and releases it outside.
largest ocean on Earth|The Pacific covers more area than all the land on the planet.
how to improve sleep|Keep a regular schedule, avoid screens at night and keep the room dark.
what is machine learning|Programs improve at a task by finding patterns in example data.
causes of earthquakes|Stress along faults in the crust is suddenly released as seismic waves.
how to grow tomatoes|Give the seedlings full sun, regular water and a stake for support.
what do bees do for crops|Pollinators carry pollen between flowers so fruit and seeds can form.
reset a forgotten password|Click the recovery link on the sign-in page and follow the email instructions.
how are pearls formed|An oyster coats an irritant with layers of nacre over several years.
what is the speed of light|Light travels about three hundred thousand kilometres every second in vacuum.
how to train a puppy|Reward good behaviour immediately and keep training sessions short.
why do we have leap years|The orbit around the Sun takes about a quarter day more than 365 days.
what is DNA|A double helix molecule that stores the genetic instructions of living things.
how to save money|Make a monthly budget and move a fixed amount to savings on payday.
how volcanoes erupt|Molten rock full of dissolved gas forces its way up through the crust.
clean a coffee machine|Run a cycle with diluted vinegar, then rinse twice with fresh water.
what is the French Revolution|An uprising from 1789 that overthrew the monarchy in France.
how does wifi work|A router sends data to devices using radio waves in a local area.
why do cats purr|Vibrations of the laryngeal muscles produce the sound, often when content.
how to pack a suitcase|Roll soft clothes, put shoes at the bottom and keep liquids in a sealed bag.
what is renewable energy|Power from sources such as wind and solar that are naturally replenished.
treat a minor burn|Cool the skin under running water for twenty minutes and cover it loosely.
how do magnets work|Aligned electron spins create a field that attracts iron and other metals.
what is a haiku|A short Japanese poem of three lines with five, seven and five syllables.
how is glass made|Sand is melted with soda and lime at very high temperature, then cooled.""".splitlines()]

COLORS = ["red", "green", "blue", "yellow", "purple", "black"]
SHAPES = ["circle", "square", "triangle", "star", "cross"]


def draw_shape(color, shape):
    im = Image.new("RGB", (384, 384), "white")
    d = ImageDraw.Draw(im)
    if shape == "circle":
        d.ellipse([72, 72, 312, 312], fill=color)
    elif shape == "square":
        d.rectangle([80, 80, 304, 304], fill=color)
    elif shape == "triangle":
        d.polygon([(192, 60), (322, 310), (62, 310)], fill=color)
    elif shape == "star":
        a = np.pi / 2 + np.arange(10) * np.pi / 5
        r = np.where(np.arange(10) % 2, 60, 150)
        d.polygon([(float(192 + q * np.cos(t)), float(192 - q * np.sin(t))) for q, t in zip(r, a)], fill=color)
    else:
        d.rectangle([152, 60, 232, 324], fill=color)
        d.rectangle([60, 152, 324, 232], fill=color)
    return im


def draw_text(text):
    im = Image.new("RGB", (576, 384), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("arial.ttf", 30)
    line, y = "", 40
    for w in text.split():
        if d.textlength(line + w, font=font) > 520:
            d.text((28, y), line, fill="black", font=font)
            line, y = "", y + 44
        line += w + " "
    d.text((28, y), line, fill="black", font=font)
    return im


def speak(texts, paths):
    """Windows SAPI, 16 kHz mono 16-bit."""
    lines = ["Add-Type -AssemblyName System.Speech", "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer",
             "$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)"]
    for t, p in zip(texts, paths):
        t = t.replace("'", "''")
        lines.append(f"$s.SetOutputToWaveFile('{os.path.abspath(p)}',$f); $s.Speak('{t}')")
    lines.append("$s.Dispose()")
    ps = os.path.abspath(f"{os.path.dirname(paths[0])}/speak.ps1")
    open(ps, "w", encoding="utf-8-sig").write("\n".join(lines))
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps], check=True)


def load_wav(p):
    with wave.open(p) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def make():
    os.makedirs(DATA, exist_ok=True)
    for c in COLORS if Image else []:
        for s in SHAPES:
            draw_shape(c, s).save(f"{DATA}/shape_{c}_{s}.png")
    for i, (_, d) in enumerate(PAIRS):
        if Image:
            draw_text(d).save(f"{DATA}/doc_{i}.png")
    speak([d for _, d in PAIRS], [f"{DATA}/doc_{i}.wav" for i in range(len(PAIRS))])
    print("made", len(os.listdir(DATA)), "files")


def testset():
    """{name: (queries, items)} - item i answers query i. items are text str / PIL image / float32 wave."""
    q = [QP + a for a, _ in PAIRS]
    shapes = [(c, s) for c in COLORS for s in SHAPES]
    sets = {
        "text": (q, [DP + d for _, d in PAIRS]),
        "doc_image": (q, [Image.open(f"{DATA}/doc_{i}.png") for i in range(len(PAIRS))]),
        "shape_image": ([QP + f"a {c} {s}" for c, s in shapes],
                        [Image.open(f"{DATA}/shape_{c}_{s}.png") for c, s in shapes]),
        "audio": (q, [load_wav(f"{DATA}/doc_{i}.wav") for i in range(len(PAIRS))]),
    } if Image else {"text": (q, [DP + d for _, d in PAIRS])}
    return sets


def load(device="cuda"):
    from transformers import AutoModel, AutoProcessor, AutoTokenizer
    if Image:
        proc = AutoProcessor.from_pretrained(MODEL)
    else:                                   # the processor needs pillow; text works with the tokenizer alone
        proc = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.bfloat16).eval().to(device)
    return proc, model


def encode(proc, model, item):
    """One item -> L2-normalised 768-d embedding (mean pooling over tokens)."""
    if isinstance(item, str):
        x = proc(text=item, return_tensors="pt") if Image else proc(item, return_tensors="pt")
    elif isinstance(item, np.ndarray):
        x = proc(text=proc.audio_token, audio=item, return_tensors="pt")
    else:
        x = proc(text=proc.image_token, images=item, return_tensors="pt")
    x = x.to(model.device)
    for k, v in x.items():
        if v.is_floating_point():
            x[k] = v.to(model.dtype)
    with torch.inference_mode():
        h = model(**x).last_hidden_state.float()
    m = x.get("attention_mask")
    v = h[0].mean(0) if m is None or m.shape[1] != h.shape[1] else (h[0] * m[0, :, None]).sum(0) / m[0].sum()
    return torch.nn.functional.normalize(v, dim=0).cpu()


def evaluate(proc, model, ref=None):
    emb, out = {}, {}
    for name, (qs, items) in testset().items():
        Q = torch.stack([encode(proc, model, x) for x in qs])
        D = torch.stack([encode(proc, model, x) for x in items])
        S = Q @ D.T
        rank = 1 + (S > S.diag()[:, None]).sum(1)
        if not torch.isfinite(S).all():          # NaN compares False, which would read as a perfect score
            print(f"{name}: NON-FINITE embeddings, scored as total failure")
            rank = torch.full_like(rank, len(items) + 1)
        r = {"R@1": (rank == 1).float().mean().item(), "MRR": (1.0 / rank).mean().item()}
        if ref is not None:
            r["cos_q"] = (Q * ref[name][0]).sum(1).mean().item()
            r["cos_item"] = (D * ref[name][1]).sum(1).mean().item()
        emb[name], out[name] = (Q, D), r
        print(f"{name:12s} " + "  ".join(f"{k} {v:.4f}" for k, v in r.items()), flush=True)
    return emb, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    if ap.parse_args().make:
        make()
    else:
        os.makedirs(OUT, exist_ok=True)
        t = time.time()
        proc, model = load()
        emb, _ = evaluate(proc, model)
        torch.save(emb, f"{OUT}/ref.pt")
        print(f"{time.time() - t:.0f}s, peak VRAM {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
