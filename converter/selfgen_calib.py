"""Self-generated calibration data: the ORIGINAL model writes varied text, which is mixed with wikitext for Hessians.

python converter/selfgen_calib.py [--n 64] [--ngl 14]
  -> calib/selfgen/texts.jsonl, calib/selfgen_ids.npy (int32, (n_kept, 512))

Why: low-bit PTQ generalises better when calibration covers more than one domain; text sampled from the
full-precision model itself is a standard data-free choice. The prompts below only seed the topic and style.
"""
import argparse, json, os, subprocess, sys, tempfile, time, urllib.request
import numpy as np

B = os.path.abspath("tools/llama/bin")
SRC = "models/Qwen3-1.7B-BF16.gguf"
Q8 = "models/orig_q8.gguf"
PORT = 8098
PROMPTS = [
    # prose / explanation
    "The reason the ocean is salty is", "In simple terms, photosynthesis works like this:", "A short history of the printing press:",
    "Why do we dream? Scientists have proposed several explanations.", "The main causes of the First World War were",
    "How a refrigerator keeps food cold:", "The difference between weather and climate is", "Black holes form when",
    "An introduction to supply and demand:", "The human immune system protects the body by",
    # instructions / how-to
    "How to bake a simple loaf of bread at home:\n1.", "Steps to change a flat tyre:\n", "A beginner's guide to learning the guitar:",
    "Tips for writing a clear email to your manager:", "How to plant tomatoes in a small garden:",
    # code
    "def binary_search(arr, target):\n    \"\"\"Return the index of target in a sorted list, or -1.\"\"\"\n",
    "// JavaScript: debounce a function\nfunction debounce(fn, ms) {\n", "import pandas as pd\n\n# Load a CSV and compute monthly sales totals\n",
    "#include <stdio.h>\n\n/* Reverse a string in place */\n", "SELECT customers.name, COUNT(orders.id) AS n_orders\nFROM customers\n",
    "class LRUCache:\n    def __init__(self, capacity: int):\n", "fn main() {\n    // Read numbers from stdin and print their sum\n",
    # dialogue / chat-like
    "User: Can you recommend a good book for a long flight?\nAssistant:", "Q: What is the capital of Australia?\nA:",
    "Customer: My order arrived damaged. What should I do?\nSupport:", "Teacher: Today we will learn about fractions.\nStudent:",
    "Interviewer: Tell me about a time you solved a difficult problem.\nCandidate:",
    # lists / structured
    "Ten interesting facts about octopuses:\n1.", "Packing list for a weekend camping trip:\n-", "Pros and cons of electric cars:\nPros:",
    "Glossary of basic chemistry terms:\nAtom:", "Weekly meal plan for a vegetarian:\nMonday:",
    # math / reasoning
    "Problem: A train travels 120 km in 1.5 hours. What is its average speed?\nSolution:",
    "To solve the equation 3x + 7 = 22, we", "Proof that the square root of 2 is irrational:",
    "If you flip a fair coin three times, the probability of getting exactly two heads is",
    # creative
    "Once upon a time, in a village at the edge of a forest,", "The spaceship's engines fell silent as", "She opened the old letter and read:",
    "A poem about the sea:\n", "The detective looked at the muddy footprints and said,",
    # news / formal / other languages
    "BREAKING: Scientists announce a new method for", "Abstract: We study the problem of", "Dear Hiring Manager,\n\nI am writing to apply for",
    "Résumé de l'histoire de France :", "Die Geschichte Berlins beginnt im", "La receta tradicional de la paella valenciana:",
    "Türkiye'nin en büyük şehirleri", "日本の四季について説明します。", "Краткая история Москвы:",
    # science / tech
    "How GPUs differ from CPUs:", "The basics of public-key cryptography:", "An overview of how the internet routes packets:",
    "What is a neural network? A neural network is", "The water cycle consists of", "Plate tectonics explains",
    # misc
    "Rules of chess for beginners:", "The best way to prepare for a marathon is", "A review of a fictional restaurant:",
    "Instructions for assembling a bookshelf:", "Notes from a lecture on Roman architecture:", "A day in the life of a nurse:",
    "Frequently asked questions about solar panels:\nQ:", "The causes and effects of inflation:",
]


def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--ngl", type=int, default=14)
    ap.add_argument("--seq-len", type=int, default=512)
    a = ap.parse_args()
    os.makedirs("calib/selfgen", exist_ok=True)
    if not os.path.exists(Q8):
        subprocess.run([f"{B}/llama-quantize.exe", SRC, Q8, "Q8_0"], check=True, capture_output=True)
    log = open("calib/selfgen/server.log", "w")
    srv = subprocess.Popen([f"{B}/llama-server.exe", "-m", Q8, "-ngl", str(a.ngl), "-c", "1024", "--port", str(PORT),
                            "-np", "1"], stdout=log, stderr=subprocess.STDOUT)
    texts = []
    try:
        for _ in range(240):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except Exception:
                time.sleep(0.5)
        t0 = time.time()
        for i in range(a.n):
            p = PROMPTS[i % len(PROMPTS)]
            r = post({"prompt": p, "n_predict": a.seq_len + 16, "temperature": 0.9, "top_p": 0.95,
                      "seed": 1000 + i, "cache_prompt": False})
            texts.append(p + r["content"])
            print(f"{i + 1}/{a.n}  {r['timings']['predicted_per_second']:.0f} tok/s  {time.time() - t0:.0f}s", flush=True)
    finally:
        srv.terminate(); srv.wait(timeout=30)
    with open("calib/selfgen/texts.jsonl", "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    rows = []
    for t in texts:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write(t)
        out = subprocess.run([f"{B}/llama-tokenize.exe", "-m", SRC, "-f", tf.name, "--ids", "--log-disable",
                              "--no-parse-special"], capture_output=True, text=True, encoding="utf-8").stdout
        os.remove(tf.name)
        ids = json.loads(out.strip().splitlines()[-1])
        if len(ids) >= a.seq_len:
            rows.append(ids[:a.seq_len])
    arr = np.array(rows, dtype=np.int32)
    np.save("calib/selfgen_ids.npy", arr)
    print(f"kept {len(rows)}/{len(texts)} sequences of {a.seq_len} tokens -> calib/selfgen_ids.npy")


if __name__ == "__main__":
    main()
