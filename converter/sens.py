import subprocess, json, os, re, sys, time
B=os.path.abspath("tools/llama/bin"); M="models/Qwen3-1.7B-BF16.gguf"; IM="models/imatrix.gguf"
TEST=[os.path.join(r,f) for r,_,fs in os.walk("data") for f in fs if f=="wiki.test.raw"][0]
NL=28
def quant(out, overrides, base="Q8_0"):
    a=[f"{B}/llama-quantize.exe","--imatrix",IM,"--token-embedding-type","q8_0","--output-tensor-type","q8_0"]
    for pat,t in overrides: a+=["--tensor-type",f"{pat}={t}"]
    a+=[M,out,base]
    r=subprocess.run(a,capture_output=True,text=True)
    if r.returncode: print(r.stderr[-1500:],r.stdout[-500:]); raise SystemExit(1)
def ppl(path, chunks=40):
    r=subprocess.run([f"{B}/llama-perplexity.exe","-m",path,"-f",TEST,"-c","512","--chunks",str(chunks),"-ngl","99"],capture_output=True,text=True)
    m=re.search(r"Final estimate: PPL = ([\d.]+)",r.stdout+r.stderr); return float(m.group(1))
if __name__=="__main__":
    types=sys.argv[1].split(",")
    res=json.load(open("runs/sens.json")) if os.path.exists("runs/sens.json") else {}
    if "base" not in res:
        quant("models/tmp.gguf",[]); res["base"]=ppl("models/tmp.gguf"); print("base",res["base"],flush=True)
    for t in types:
        for i in range(NL):
            k=f"{t}:{i}"
            if k in res: continue
            quant("models/tmp.gguf",[(rf"blk\.{i}\.",t)]); res[k]=ppl("models/tmp.gguf")
            print(k,res[k],round(res[k]-res["base"],4),flush=True)
            json.dump(res,open("runs/sens.json","w"),indent=1)
