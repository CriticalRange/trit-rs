import json, os, subprocess, re, sys
sys.path.insert(0,"scripts")
from sens import quant, ppl, B, NL
S=json.load(open("runs/sens.json")); base=S["base"]
BPW={"q2_k":2.625,"q3_k":3.4375,"q4_k":4.5,"q6_k":6.5625}
def d(t,i): return 0.0 if t=="q6_k" else max(S[f"{t}:{i}"]-base,0.0)   # clamp noise
def alloc(budget_bpw):
    # DP over layers, budget in units of 0.0625 bpw*layer
    U=16; B_=int(round(budget_bpw*U*NL)); INF=1e9
    best=[{0:(0.0,[])}]
    cur={0:(0.0,[])}
    for i in range(NL):
        nxt={}
        for used,(c,ch) in cur.items():
            for t,b in BPW.items():
                u=used+int(round(b*U)); 
                if u>B_: continue
                nc=c+d(t,i)
                if u not in nxt or nxt[u][0]>nc: nxt[u]=(nc,ch+[t])
        # prune dominated
        items=sorted(nxt.items()); cur={}; m=INF
        for u,(c,ch) in items:
            if c<m: cur[u]=(c,ch); m=c
    u,(c,ch)=min(cur.items(),key=lambda kv:kv[1][0])
    return ch,c
def size(p): return os.path.getsize(p)/1e6
out={}
for name,ubase,Q in [("3bit-budget","q3_k","Q3_K"),("4bit-budget","q4_k","Q4_K")]:
    ch,c=alloc(BPW[ubase]); print(name,"layers:",ch,"predicted dPPL",round(c,3),flush=True)
    uni=f"models/uni_{ubase}.gguf"; mix=f"models/mix_{ubase}.gguf"
    quant(uni,[],base=Q); quant(mix,[(rf"blk\.{i}\.",t) for i,t in enumerate(ch)])
    out[name]={"layers":ch,"uniform":{"mb":size(uni),"ppl":ppl(uni,150)},"mixed":{"mb":size(mix),"ppl":ppl(mix,150)}}
    print(name,out[name]["uniform"],out[name]["mixed"],flush=True)
    json.dump(out,open("runs/final.json","w"),indent=1)
