import sys, os, re, numpy as np, torch, torchaudio
sys.path.insert(0,'.'); sys.path.insert(0,'../25_transformer')
import shared
from audio_utils import original_wave
from dataset_plan import PlanDataset
from stage2_wer import item_basename, load_references, resolve_source_filelists
bundle=torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model=bundle.get_model().cuda().eval()
labels=bundle.get_labels(); ch2id={c:i for i,c in enumerate(labels)}
def targets(text):
    s=text.upper().replace('\u2019',"'"); s=re.sub(r"[^A-Z' ]+"," ",s)
    out=[]
    for w in s.split(): out += [ch2id[c] for c in w if c in ch2id] + [ch2id['|']]
    return out
def align(wav16,text):
    x=torch.from_numpy(wav16).unsqueeze(0).cuda()
    with torch.no_grad(): logits,_=model(x)
    lp=torch.log_softmax(logits,-1); tt=targets(text)
    if not tt: return []
    t=torch.tensor([tt],device='cuda')
    al,sc=torchaudio.functional.forced_align(lp,t,blank=0)
    spans=torchaudio.functional.merge_tokens(al[0],sc[0].exp())
    words=[]; cur=None
    for tok,sp in zip(tt,spans):
        if labels[tok]=='|':
            if cur: words.append(cur); cur=None
        else: cur=[sp.start,sp.end] if cur is None else [cur[0],sp.end]
    if cur: words.append(cur)
    return [(s*0.02,(e+1)*0.02) for s,e in words]
ds=PlanDataset('data/genshin_plus_extras/val_stage2.txt',max_frames=None,train=False,cache_dir='plans',require_cache=True)
refs=load_references(resolve_source_filelists(None))
stats={'qwen':[],'ctc':[]}; nmatch=0; n=0; diffs=[]
for i in range(0,len(ds),80):
    it=ds[i]; base=item_basename(str(it['phone']))
    if base not in refs: continue
    w48=original_wave(str(it['phone']))
    if isinstance(w48,tuple): w48=w48[0]
    if w48 is None: continue
    x=torch.from_numpy(np.asarray(w48,dtype=np.float32)); x=torchaudio.functional.resample(x,48000,16000)
    words=align(x.numpy(),refs[base])
    c=torch.load(str(it['phone']).replace('.phone_ids','.cond'),map_location='cpu',weights_only=False)
    ws=np.asarray(c['word_start_f']).astype(float)*0.04; wd=np.asarray(c['word_slot_f']).astype(float)*0.04
    if len(words)<2 or ws.size<2: continue
    n+=1
    if len(words)==ws.size: nmatch+=1
    else: diffs.append((len(words),ws.size))
    d=np.array([e-s for s,e in words]); st=np.array([s for s,_ in words])
    stats['ctc'].append((d.max()/np.median(d), int((np.diff(st)==0).sum())))
    stats['qwen'].append((wd.max()/np.median(wd), int((np.diff(ws)==0).sum())))
    if n>=80: break
print('clips',n,'word-count match',nmatch,f'({100*nmatch/max(n,1):.1f}%)','mismatches',diffs[:5])
for k in stats:
    a=np.array(stats[k]); print(f'{k}: median outlier {np.median(a[:,0]):.1f}  mean equal-start {a[:,1].mean():.2f}  clips with eq {100*(a[:,1]>0).mean():.0f}%')
