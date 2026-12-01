import sys, numpy as np, torch, torchaudio, soundfile as sf, re
sys.path.insert(0,'.'); sys.path.insert(0,'../25_transformer')
import shared
from dataset_plan import PlanDataset
from stage2_wer import item_basename, load_references, resolve_source_filelists
from audio_utils import original_wave

bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
model = bundle.get_model().cuda().eval()
labels = bundle.get_labels()
print('bundle', bundle.sample_rate, 'labels', ''.join(labels)[:40])
ch2id = {c: i for i, c in enumerate(labels)}

def norm_targets(text):
    s = text.upper().replace('\u2019', "'")
    s = re.sub(r"[^A-Z' ]+", " ", s)
    words = s.split()
    chars = []
    for w in words:
        chars += [c for c in w if c in ch2id]
        chars.append('|')
    return [ch2id[c] for c in chars], len(words)

def align_words(wav16, text):
    x = torch.from_numpy(wav16).unsqueeze(0).cuda()
    with torch.no_grad():
        logits, _ = model(x)
    lp = torch.log_softmax(logits, dim=-1)          # (1,T,C)
    tgt, nw = norm_targets(text)
    t = torch.tensor([tgt], dtype=torch.long, device='cuda')
    al, sc = torchaudio.functional.forced_align(lp, t, blank=0)
    spans = torchaudio.functional.merge_tokens(al[0], sc[0].exp())
    # walk chars, split on '|'
    words=[]; cur=None
    for tok, sp in zip(tgt, spans):
        st, en = sp.start, sp.end
        ch = labels[tok]
        if ch == '|':
            if cur: words.append(cur); cur=None
        else:
            if cur is None: cur=[st,en]
            else: cur[1]=en
    if cur: words.append(cur)
    hop = 320/16000
    return [(s*hop, (e+1)*hop) for s,e in words], nw

ds=PlanDataset('data/genshin_plus_extras/val_stage2.txt',max_frames=None,train=False,cache_dir='plans',require_cache=True)
refs=load_references(resolve_source_filelists(None))
want=['Paimon_English__235204','Paimon_English__169101','Klee_English__104581','Mamoru_English__353986']
for i in range(len(ds)):
    base=item_basename(str(ds.items[i]['phone']))
    if not any(base.startswith(w) for w in want): continue
    it=ds[i]; w48=original_wave(str(it['phone']))
    if isinstance(w48,tuple): w48=w48[0]
    if w48 is None: continue
    x=torch.from_numpy(np.asarray(w48,dtype=np.float32))
    if 48000!=16000: x=torchaudio.functional.resample(x,48000,16000)
    words,nw=align_words(x.numpy(), refs[base])
    d=[(e-s) for s,e in words]
    med=np.median(d) if d else 1
    print(f"\n{base} reg={float(it['register_st']):.1f} words {len(words)}/{nw}")
    print('  durs', [round(v,2) for v in d[:14]], 'outlier', round(max(d)/med,1) if d else None)
    # collisions
    starts=[s for s,_ in words]
    print('  equal-start pairs', int(sum(1 for a,b in zip(starts,starts[1:]) if abs(a-b)<1e-6)),
          ' min dur ms', round(1000*min(d),0) if d else None)
