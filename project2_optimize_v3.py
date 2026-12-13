import argparse
import csv
import json
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import project2_refine as prev
from project2_predict_v3 import messages
from reward import arithmetic_reward, parse_answer

ROOT = Path('optimize_v3')
OLD = Path('optimize_v2')
STYLE = 'scratchpad'
SEED = 44


def trace_for_training_row(row):
    assert row['id'].startswith('train_') and 'answer' in row
    s = row['expression'].replace(' ', '')
    y = int(row['answer'])
    patterns = [r'(\d+)\*(\d+)-(\d+)', r'\((\d+)-(\d+)\)\*(\d+)', r'(\d+)\+(\d+)\*(\d+)', r'(\d+)([+*\-])(\d+)']
    for k, pattern in enumerate(patterns):
        m = re.fullmatch(pattern, s)
        if not m:
            continue
        if k == 0:
            a, b, c = map(int, m.groups())
            tens, ones = divmod(b, 10)
            p, q = a * ones, a * tens
            product = p + 10*q
            result = product - c
            trace = [f'{a} * {ones} = {p}', f'{a} * {tens} = {q}', f'{p} + {10*q} = {product}', f'{product} - {c} = {result}']
        elif k == 1:
            a, b, c = map(int, m.groups())
            d = a-b
            result = d*c
            trace = [f'{a} - {b} = {d}', f'{d} * {c} = {result}']
        elif k == 2:
            a, b, c = map(int, m.groups())
            d = b*c
            result = a+d
            trace = [f'{b} * {c} = {d}', f'{a} + {d} = {result}']
        else:
            a, op, b = m.groups()
            a, b = int(a), int(b)
            result = a+b if op == '+' else a-b if op == '-' else a*b
            trace = [f'{a} {op} {b} = {result}']
        assert result == y, (row['id'], s, result, y)
        target = '\n'.join(trace + [f'FINAL: {y}'])
        assert parse_answer(target) == y
        return target
    raise ValueError(f'Unknown training expression: {s}')


def training_rows():
    rows = prev.rows('train.csv')
    assert len(rows) == len({r['id'] for r in rows}) == 1800
    assert all(r['id'].startswith('train_') and 'answer' in r for r in rows)
    return rows


def selected_rows(seed, mode):
    rng = random.Random(seed)
    rows = training_rows()
    simple = [r for r in rows if r['difficulty'] == 'easy' or (r['difficulty'] == 'medium' and '+' not in r['expression'])]
    mixed = [r for r in rows if r not in simple]
    assert len(simple) == len(mixed) == 900
    if mode == 'sft':
        chosen = simple + mixed + mixed
    else:
        chosen = rng.sample(simple, 300) + mixed + mixed
    rng.shuffle(chosen)
    return chosen


def sft(a):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, set_seed
    set_seed(a.seed)
    model, tok, bf16, n = prev.adapter_model(a.adapter)
    model.config.use_cache = False
    data = selected_rows(a.seed, 'sft')
    examples = []
    longest = 0
    for r in data:
        prompt = tok.apply_chat_template(messages(r['expression'], STYLE), tokenize=False, add_generation_prompt=True)
        prefix = tok(prompt, add_special_tokens=False)['input_ids']
        target = tok(trace_for_training_row(r), add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
        assert len(prefix) <= 384 and len(target) <= 128
        longest = max(longest, len(target))
        examples.append({'input_ids':prefix+target, 'labels':[-100]*len(prefix)+target})
    print(f'Maximum training target tokens: {longest}; training examples per epoch: {len(examples)}', flush=True)

    def collate(batch):
        width = ((max(len(x['input_ids']) for x in batch)+7)//8)*8
        ids, labels, mask = [], [], []
        for x in batch:
            size = len(x['input_ids'])
            ids.append(x['input_ids'] + [tok.pad_token_id]*(width-size))
            labels.append(x['labels'] + [-100]*(width-size))
            mask.append([1]*size + [0]*(width-size))
        return {k:torch.tensor(v,dtype=torch.long) for k,v in [('input_ids',ids),('labels',labels),('attention_mask',mask)]}

    cfg = TrainingArguments(output_dir=str(a.output),num_train_epochs=a.epochs,
        per_device_train_batch_size=2,gradient_accumulation_steps=8,learning_rate=a.lr,
        warmup_ratio=0.03,lr_scheduler_type='cosine',fp16=not bf16,bf16=bf16,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
        logging_steps=20,save_strategy='no',report_to='none',disable_tqdm=True,
        seed=a.seed,data_seed=a.seed,remove_unused_columns=False,label_names=['labels'])
    trainer=Trainer(model=model,args=cfg,train_dataset=Dataset.from_list(examples),data_collator=collate)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats();trainer.train()
    prev.save_training(trainer,tok,a.output,start,n,dict(method='scratchpad SFT',initial_adapter=str(a.adapter),
        epochs=a.epochs,lr=a.lr,prompt=STYLE,training_rows=len(data),unique_rows=len({r['id'] for r in data}),
        training_seed=a.seed,targets='deterministic intermediate steps derived only from supplied training questions; verified against supplied answers'))


def grpo(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    model,tok,bf16,n=prev.adapter_model(a.adapter)
    data=selected_rows(a.seed,'grpo')
    ds=Dataset.from_list([{'prompt':messages(r['expression'],STYLE),'answer':int(r['answer'])} for r in data])
    assert all(len(tok.apply_chat_template(x['prompt'],tokenize=True,add_generation_prompt=True))<=384 for x in ds)
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps,
        per_device_train_batch_size=2,gradient_accumulation_steps=4,num_generations=4,
        max_prompt_length=384,max_completion_length=128,learning_rate=a.lr,
        temperature=0.9,top_p=1.0,top_k=None,beta=0.01,loss_type='grpo',num_iterations=1,
        fp16=not bf16,bf16=bf16,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,
        save_strategy='no',report_to='none',remove_unused_columns=False,seed=a.seed,disable_tqdm=True)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs=arithmetic_reward,train_dataset=ds)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats();trainer.train()
    prev.save_training(trainer,tok,a.output,start,n,dict(method='scratchpad GRPO',initial_adapter=str(a.adapter),
        steps=a.steps,lr=a.lr,group_size=4,temperature=0.9,beta=0.01,prompt=STYLE,
        reward='starter exact-match reward',training_rows=len(data),max_completion_length=128,training_seed=a.seed))


def stage(name, script, args, expected):
    marker=ROOT/(name+'.done')
    if marker.is_file() and all(Path(p).is_file() for p in expected):
        print('Reusing '+name,flush=True);return
    cmd=[sys.executable,'-u',script,*map(str,args)]
    print('\nStarting '+name+'\n'+' '.join(cmd),flush=True)
    with (ROOT/(name+'.log')).open('w',encoding='utf-8') as log:
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as proc:
            for line in proc.stdout:
                log.write(line);log.flush()
                if 'The following generation flags are not valid' not in line:
                    print(line,end='',flush=True)
            if proc.wait()!=0:
                raise RuntimeError(f'{name} failed. See {ROOT/(name+".log")}')
    assert all(Path(p).is_file() for p in expected),name
    marker.write_text('completed\n')


def train(name,mode,source,*extra):
    out=ROOT/name
    stage(name,'project2_optimize_v3.py',[mode,'--adapter',source,'--output',out,*extra],
          [out/'adapter/adapter_model.safetensors',out/'stats.json',out/'history.json'])
    return out/'adapter'


def validate(name,adapter):
    path=ROOT/(name+'_validation.csv')
    stage(name+'_eval','project2_predict_v3.py',['--adapter',adapter,'--style',STYLE,'--data','validation.csv','--output',path],
          [path,path.with_suffix('.jsonl')])
    return path,prev.score(path)


def main():
    import matplotlib.pyplot as plt
    import torch
    assert torch.cuda.is_available(), 'Select a GPU runtime.'
    ROOT.mkdir(exist_ok=True)
    for r in training_rows(): trace_for_training_row(r)
    old=prev.read_json(OLD/'best.json')
    old=dict(old,experiment='Exp11 previous GRPO',prompt='examples')
    assert prev.score(old['validation_file'])['overall']==old['overall']
    summary=[old]
    prev.show_score(old['experiment'],old)
    def record(name,adapter,eligible):
        path,metrics=validate(name,adapter)
        stats=prev.read_json(adapter.parent/'stats.json')
        row=dict(experiment=name,adapter=str(adapter),validation_file=str(path),prompt=STYLE,
            eligible_for_submission=eligible,**metrics,training_seconds=stats['seconds'],trainable_parameters=stats['trainable_parameters'])
        summary.append(row);prev.show_score(name,row);prev.write_json(ROOT/'summary.json',summary)
        return row
    first=train('exp12_scratchpad','sft',OLD/'exp10_sft/adapter','--epochs','2','--lr','2e-4','--seed','44')
    row1=record('exp12_scratchpad',first,False)
    second=train('exp13_scratchpad','sft',first,'--epochs','2','--lr','1e-4','--seed','45')
    row2=record('exp13_scratchpad',second,False)
    best_sft=max([row1,row2],key=lambda x:x['overall'])
    if row2['overall'] >= row1['overall']+0.015 and row2['overall']<0.97:
        third=train('exp14_scratchpad','sft',second,'--epochs','2','--lr','8e-5','--seed','46')
        row3=record('exp14_scratchpad',third,False)
        best_sft=max([best_sft,row3],key=lambda x:x['overall'])
    adapted=train('exp15_grpo','grpo',best_sft['adapter'],'--steps','40','--lr','5e-6','--seed','47')
    row4=record('exp15_grpo',adapted,True)
    if row4['overall']>=best_sft['overall'] and row4['overall']>=old['overall'] and row4['overall']<0.99:
        more=train('exp16_grpo','grpo',adapted,'--steps','40','--lr','5e-6','--seed','48')
        record('exp16_grpo',more,True)
    best=max((r for r in summary if r['eligible_for_submission']),key=lambda r:r['overall'])
    prev.write_json(ROOT/'summary.json',summary);prev.write_json(ROOT/'best.json',best)
    print('\nFINAL VALIDATION COMPARISON',flush=True)
    for r in summary:prev.show_score(r['experiment'],r)
    print('Selected:',best['experiment'],flush=True)
    final=ROOT/'submission_final.csv'
    if best is old:
        shutil.copyfile(OLD/'submission_final.csv',final)
        shutil.copyfile(OLD/'submission_final.jsonl',final.with_suffix('.jsonl'))
        cmd=f'python project2_optimize_v2.py predict --adapter {best["adapter"]} --data test.csv --output {final}'
    else:
        stage('final_predict','project2_predict_v3.py',['--adapter',best['adapter'],'--style',STYLE,'--data','test.csv','--output',final],[final,final.with_suffix('.jsonl')])
        cmd=f'python project2_predict_v3.py --adapter {best["adapter"]} --style {STYLE} --data test.csv --output {final}'
    (ROOT/'inference_command.txt').write_text(cmd+'\n')
    pred,sample=prev.rows(final),prev.rows('sample_submission.csv')
    assert len(pred)==len(sample)==600 and list(pred[0])==['id','answer']
    assert [r['id'] for r in pred]==[r['id'] for r in sample] and len({r['id'] for r in pred})==600
    assert all(str(int(r['answer']))==r['answer'] for r in pred)
    cols=['experiment','overall','easy','medium','hard','invalid','eligible_for_submission','training_seconds','trainable_parameters','adapter','prompt','validation_file']
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');w.writeheader();w.writerows(summary)
    fig,ax=plt.subplots(figsize=(12,5));x=list(range(len(summary)))
    for k,offset in zip(('overall','easy','medium','hard'),(-.27,-.09,.09,.27)):
        ax.bar([i+offset for i in x],[100*r[k] for r in summary],width=.17,label=k)
    ax.set_xticks(x,[r['experiment'] for r in summary],rotation=25,ha='right');ax.set_ylim(0,100)
    ax.set_ylabel('Validation accuracy (%)');ax.legend();fig.tight_layout();fig.savefig(ROOT/'accuracy_comparison.png',dpi=160);plt.close(fig)
    for history in ROOT.glob('*/history.json'):
        points=[(r['step'],r['reward']) for r in prev.read_json(history) if 'reward' in r and 'step' in r]
        if points:
            fig,ax=plt.subplots(figsize=(8,4));x,y=zip(*points);ax.plot(x,y);ax.set_xlabel('Optimizer step');ax.set_ylabel('Mean sampled reward');ax.set_title(history.parent.name);fig.tight_layout();fig.savefig(history.parent/'reward.png',dpi=160);plt.close(fig)
    with zipfile.ZipFile('optimize_v3_artifacts.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for folder in [ROOT,OLD/'exp10_sft',OLD/'exp11_grpo']:
            for p in folder.rglob('*'):
                if p.is_file() and not p.name.endswith('.done'):z.write(p)
        for p in ['project2_optimize_v3.py','project2_predict_v3.py','project2_optimize_v2.py','project2_refine.py','baseline.py','reward.py','requirements.txt',OLD/'best.json',OLD/'summary.csv',OLD/'exp11_grpo_validation.csv',OLD/'exp11_grpo_validation.jsonl']:
            if Path(p).is_file():z.write(p)
    print('Submission verified: 600 rows, 2 columns. Backup ready: optimize_v3_artifacts.zip',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True);sub.add_parser('all')
    for mode in ('sft','grpo'):
        q=sub.add_parser(mode);q.add_argument('--adapter',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
        q.add_argument('--lr',type=float,required=True);q.add_argument('--seed',type=int,required=True)
        q.add_argument('--epochs' if mode=='sft' else '--steps',type=int,required=True)
    a=p.parse_args()
    if a.mode=='all':main()
    else:{'sft':sft,'grpo':grpo}[a.mode](a)
