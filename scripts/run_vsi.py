import argparse,json,random,re
from pathlib import Path
import numpy as np,torch
import torch.nn as nn
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration

def num(x):
 m=re.search(r'-?\\d+(?:\\.\\d+)?',str(x).replace(',','')); return float(m.group()) if m else None

def metric(rows):
 em=[]; mr=[]; err=[]
 for r in rows:
  p,t=num(r['prediction']),num(r['answer'])
  if p is None or t in (None,0): em.append(0.);mr.append(0.);continue
  e=abs(p-t);err.append(e);em.append(float(p==t));mr.append(float(np.mean([e/abs(t)<=1-x for x in np.arange(.5,.951,.05)])))
 return {'n':len(rows),'exact_match':float(np.mean(em)),'mra':float(np.mean(mr)),'mae':float(np.mean(err)) if err else None}

class SAE(nn.Module):
 def __init__(self,d):
  super().__init__();self.enc=nn.Linear(d,2*d);self.dec=nn.Linear(2*d,d,bias=False)
 def forward(self,x):
  z=self.enc(x).relu();v,i=z.topk(min(8,z.shape[-1]),dim=-1);z=torch.zeros_like(z).scatter_(-1,i,v);return self.dec(z),z

class Runner:
 def __init__(self,name,root,frames,layer):
  self.root=root;self.frames=frames;self.model_layer=layer;self.proc=AutoProcessor.from_pretrained(name)
  dt=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
  self.model=Qwen3VLForConditionalGeneration.from_pretrained(name,torch_dtype=dt,device_map='auto').eval();self.block=self.model.model.visual.blocks[layer]
 def run(self,r,capture=False,direction=None,alpha=0.):
  import decord
  p=Path(r['video']);p=p if p.is_absolute() else self.root/p
  vr=decord.VideoReader(str(p),ctx=decord.cpu(0));ids=np.linspace(0,len(vr)-1,min(self.frames,len(vr)),dtype=int)
  fs=[Image.fromarray(vr[int(i)].asnumpy()).convert('RGB') for i in ids]
  msg=[{'role':'user','content':[{'type':'video','video':fs},{'type':'text','text':r['question']+' Answer with a single number.'}]}]
  prompt=self.proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
  x=self.proc(text=[prompt],videos=[fs],padding=True,return_tensors='pt');x={k:v.to(self.model.device) if isinstance(v,torch.Tensor) else v for k,v in x.items()};cache={}
  def hook(m,i,out):
   if capture:cache['h']=out.detach().float().mean(-2).squeeze(0).cpu()
   if direction is not None:out=out+alpha*direction.to(out.device,out.dtype).view(*([1]*(out.ndim-1)),-1)
   return out
  h=self.block.register_forward_hook(hook)
  try:
   with torch.inference_mode():y=self.model.generate(**x,max_new_tokens=16,do_sample=False)
  finally:h.remove()
  return self.proc.batch_decode(y[:,x['input_ids'].shape[1]:],skip_special_tokens=True)[0].strip(),cache.get('h')

def main():
 p=argparse.ArgumentParser();p.add_argument('--data-jsonl',type=Path,required=True);p.add_argument('--video-root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('runs/vsi'));p.add_argument('--model',default='Qwen/Qwen3-VL-4B-Instruct');p.add_argument('--type',default='object_counting');p.add_argument('--frames',type=int,default=16);p.add_argument('--layer',type=int,default=23);p.add_argument('--seed',type=int,default=42);a=p.parse_args()
 random.seed(a.seed);torch.manual_seed(a.seed);a.out.mkdir(parents=True,exist_ok=True)
 rows=[json.loads(s) for s in a.data_jsonl.read_text().splitlines() if s.strip()];rows=[r for r in rows if r.get('question_type',a.type)==a.type]
 if len(rows)<=50:raise ValueError('Need >50 task examples')
 random.shuffle(rows);cal,held=rows[:50],rows[50:]
 (a.out/'split.json').write_text(json.dumps({'protocol':'50 labeled examples from supplied test split; test-adapted','calibration_ids':[r['id'] for r in cal],'heldout_ids':[r['id'] for r in held]},indent=2))
 run=Runner(a.model,a.video_root,a.frames,a.layer);base=[];acts=[]
 for r in tqdm(cal,desc='baseline'):
  y,h=run.run(r,True);base.append({**r,'prediction':y});acts.append(h)
 x=torch.stack(acts);mean=x.mean(0);x=(x-mean).to(run.model.device);sae=SAE(x.shape[-1]).to(run.model.device);opt=torch.optim.AdamW(sae.parameters(),lr=1e-3)
 for _ in range(80):
  rec,z=sae(x);loss=(rec-x).square().mean();opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():sae.dec.weight.copy_(nn.functional.normalize(sae.dec.weight,dim=0))
 with torch.no_grad():z=sae(x)[1]
 ok=torch.tensor([num(r['prediction'])==num(r['answer']) for r in base],device=x.device)
 rank=(z[ok].mean(0)-z[~ok].mean(0)).abs() if ok.any() and (~ok).any() else z.var(0);features=rank.topk(8).indices.tolist();trials=[]
 for f in features:
  d=sae.dec.weight[:,f].detach()
  for alpha in [.1,.25,.5,.75]:
   for sign in [1.,-1.]:
    rr=[]
    for r in cal:
     y,_=run.run(r,direction=d,alpha=alpha*sign);rr.append({**r,'prediction':y})
    trials.append({'feature':f,'alpha':alpha*sign,**metric(rr)})
 best=max(trials,key=lambda q:q['mra']);enabled=best['mra']>metric(base)['mra'];d=sae.dec.weight[:,best['feature']].detach() if enabled else None;heldrows=[]
 for r in tqdm(held,desc='held-out'):
  y,_=run.run(r,direction=d,alpha=best['alpha'] if enabled else 0.);heldrows.append({**r,'prediction':y})
 (a.out/'policy.json').write_text(json.dumps({'task':a.type,'feature':best['feature'] if enabled else None,'alpha':best['alpha'] if enabled else 0.,'enabled':enabled,'baseline':metric(base),'selected_action':best},indent=2));(a.out/'metrics.json').write_text(json.dumps({'heldout':metric(heldrows),'warning':'test-adapted protocol, not untouched official test'},indent=2));(a.out/'heldout.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in heldrows));torch.save(sae.state_dict(),a.out/'sae.pt');(a.out/'calibration_search.json').write_text(json.dumps(trials,indent=2));print(metric(heldrows))
if __name__=='__main__':main()
