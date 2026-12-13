import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import project2_refine as prev
from reward import parse_answer, arithmetic_reward, INVALID

ROOT = Path('optimize_v2')
OLD = Path('refine_v1')
SEED = 42
STYLE = 'examples'


def read_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2), encoding='utf-8')


def graded_reward(completions, answer, **kwargs):
    out = []
    for completion, label in zip(completions, answer):
        text = completion[0]['content'] if isinstance(completion, list) else completion
        p, y = parse_answer(text), int(label)
        if p == INVALID:
            out.append(0.0)
        elif p == y:
            out.append(1.0)
        else:
            proximity = 1.0 / (1.0 + abs(p-y) / max(1, abs(y)))
            ps, ys = str(abs(p)), str(abs(y))
            width = max(len(ps), len(ys))
            ps, ys = ps.zfill(width), ys.zfill(width)
            digit_match = sum(a == b for a, b in zip(ps, ys)) / width
            if (p < 0) != (y < 0):
                digit_match *= 0.5
            out.append(0.1 + 0.10 * proximity + 0.10 * digit_match)
    return out


def training_rows():
    data = prev.rows('train.csv')
    assert len(data) == 1800 and len({r['id'] for r in data}) == 1800
    assert all(r['id'].startswith('train_') and 'answer' in r for r in data)
    return data


def sft(a):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, set_seed
    set_seed(SEED)
    model, tok, bf16, n = prev.adapter_model(a.adapter)
    model.config.use_cache = False
    data = training_rows()
    rng = random.Random(SEED)
    easy = [r for r in data if r['difficulty'] == 'easy']
    medium = [r for r in data if r['difficulty'] == 'medium']
    hard = [r for r in data if r['difficulty'] == 'hard']
    selected = rng.sample(easy, 300) + medium + hard + hard
    rng.shuffle(selected)
    examples = []
    for r in selected:
        prompt = tok.apply_chat_template(prev.messages(r['expression'], STYLE), tokenize=False, add_generation_prompt=True)
        prefix = tok(prompt, add_special_tokens=False)['input_ids']
        target = tok(f'FINAL: {int(r["answer"])}', add_special_tokens=False)['input_ids'] + [tok.eos_token_id]
        assert len(prefix) <= 384
        examples.append(dict(input_ids=prefix+target, labels=[-100]*len(prefix)+target))

    def collate(batch):
        width = ((max(len(x['input_ids']) for x in batch)+7)//8)*8
        ids, labels, mask = [], [], []
        for x in batch:
            size = len(x['input_ids'])
            ids.append(x['input_ids']+[tok.pad_token_id]*(width-size))
            labels.append(x['labels']+[-100]*(width-size))
            mask.append([1]*size+[0]*(width-size))
        return {k:torch.tensor(v,dtype=torch.long) for k,v in [('input_ids',ids),('labels',labels),('attention_mask',mask)]}

    cfg = TrainingArguments(output_dir=str(a.output), num_train_epochs=1,
        per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=1e-4,
        warmup_ratio=0.05, lr_scheduler_type='cosine', fp16=not bf16, bf16=bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        logging_steps=10, save_strategy='no', report_to='none', disable_tqdm=True,
        seed=SEED, data_seed=SEED, remove_unused_columns=False, label_names=['labels'])
    trainer = Trainer(model=model,args=cfg,train_dataset=Dataset.from_list(examples),data_collator=collate)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    prev.save_training(trainer,tok,a.output,start,n,dict(method='continued SFT',initial_adapter=str(a.adapter),
        epochs=1,lr=1e-4,prompt=STYLE,training_rows=len(selected),unique_rows=len({r['id'] for r in selected}),
        sampling={'easy':300,'medium':600,'hard':1200},targets='provided final answers only'))


def grpo(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed)
    model,tok,bf16,n=prev.adapter_model(a.adapter)
    data=training_rows()
    rng=random.Random(a.seed)
    easy=[r for r in data if r['difficulty']=='easy']
    medium=[r for r in data if r['difficulty']=='medium']
    hard=[r for r in data if r['difficulty']=='hard']
    selected=rng.sample(easy,200)+medium+hard+hard
    rng.shuffle(selected)
    ds=Dataset.from_list([{'prompt':prev.messages(r['expression'],STYLE),'answer':int(r['answer'])} for r in selected])
    assert all(len(tok.apply_chat_template(x['prompt'],tokenize=True,add_generation_prompt=True)) <=384 for x in ds)
    cfg=GRPOConfig(output_dir=str(a.output),max_steps=a.steps,
        per_device_train_batch_size=2,gradient_accumulation_steps=4,num_generations=8,
        max_prompt_length=384,max_completion_length=128,learning_rate=a.lr,
        temperature=1.0,top_p=1.0,top_k=None,beta=0.01,loss_type='grpo',num_iterations=1,
        fp16=not bf16,bf16=bf16,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=5,
        save_strategy='no',report_to='none',remove_unused_columns=False,seed=a.seed,disable_tqdm=True)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,
        reward_funcs=graded_reward if a.reward=='graded' else arithmetic_reward,train_dataset=ds)
    start=time.monotonic();torch.cuda.reset_peak_memory_stats()
    trainer.train()
    prev.save_training(trainer,tok,a.output,start,n,dict(method='GRPO',initial_adapter=str(a.adapter),
        steps=a.steps,lr=a.lr,group_size=8,temperature=1.0,beta=0.01,prompt=STYLE,
        reward=a.reward,training_rows=len(selected),sampling={'easy':200,'medium':600,'hard':1200},
        max_completion_length=128,training_seed=a.seed))


def stage(name, args, expected):
    marker=ROOT/(name+'.done')
    if marker.is_file() and all(Path(p).is_file() for p in expected):
        print('Reusing '+name,flush=True)
        return
    cmd=[sys.executable,'-u',str(Path(__file__).resolve()),*map(str,args)]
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


def train(name, mode, source, *extra):
    out=ROOT/name
    stage(name,[mode,'--adapter',source,'--output',out,*extra],
        [out/'adapter/adapter_model.safetensors',out/'stats.json',out/'history.json'])
    return out/'adapter'


def validate(name, adapter):
    path=ROOT/(name+'_validation.csv')
    stage(name+'_eval',['predict','--adapter',adapter,'--data','validation.csv','--output',path],
        [path,path.with_suffix('.jsonl')])
    return path,prev.score(path)


def main():
    import matplotlib.pyplot as plt
    import torch
    assert torch.cuda.is_available(),'Select a GPU runtime before running.'
    ROOT.mkdir(exist_ok=True)
    for path in ['train.csv','validation.csv','test.csv','sample_submission.csv','baseline.py','reward.py','requirements.txt',
                 'project2_refine.py',OLD/'sft/adapter/adapter_model.safetensors',OLD/'grpo/adapter/adapter_model.safetensors',
                 OLD/'sft_validation.csv',OLD/'grpo_validation.csv',OLD/'submission_refined.csv']:
        assert Path(path).is_file(),f'Missing {path}'
    assert read_json(OLD/'best.json')['adapter']==str(OLD/'grpo/adapter')
    summary=[]
    def add(name,adapter,path,metrics,eligible,stats):
        row=dict(experiment=name,adapter=str(adapter),validation_file=str(path),prompt=STYLE,
            eligible_for_submission=eligible,**metrics,training_seconds=stats['seconds'],
            trainable_parameters=stats['trainable_parameters'])
        summary.append(row);prev.show_score(name,metrics);write_json(ROOT/'summary.json',summary)
        return row
    def record(name,adapter,eligible):
        path,metrics=validate(name,adapter)
        return add(name,adapter,path,metrics,eligible,read_json(adapter.parent/'stats.json'))
    old_sft=add('Exp6 SFT only',OLD/'sft/adapter',OLD/'sft_validation.csv',prev.score(OLD/'sft_validation.csv'),False,read_json(OLD/'sft/stats.json'))
    old_best=add('Exp7 SFT + GRPO',OLD/'grpo/adapter',OLD/'grpo_validation.csv',prev.score(OLD/'grpo_validation.csv'),True,read_json(OLD/'grpo/stats.json'))
    first=train('exp8_gentle','grpo',old_sft['adapter'],'--steps','40','--lr','1e-5','--reward','exact','--seed','42')
    first_row=record('exp8_gentle',first,True)
    second=train('exp9_partial','grpo',old_sft['adapter'],'--steps','40','--lr','1e-5','--reward','graded','--seed','42')
    second_row=record('exp9_partial',second,True)
    continued=train('exp10_sft','sft',old_sft['adapter'])
    continued_row=record('exp10_sft',continued,False)
    if continued_row['overall'] >= old_sft['overall']:
        source=continued_row
    else:
        source=old_sft
    choice=max([first_row,second_row],key=lambda r:r['overall'])
    reward='graded' if choice['experiment']=='exp9_partial' else 'exact'
    if source is continued_row:
        extra=train('exp11_grpo','grpo',source['adapter'],'--steps','50','--lr','5e-6','--reward',reward,'--seed','43')
        record('exp11_grpo',extra,True)
    elif choice['overall'] >= old_sft['overall']:
        extra=train('exp11_grpo','grpo',choice['adapter'],'--steps','40','--lr','5e-6','--reward',reward,'--seed','43')
        record('exp11_grpo',extra,True)
    else:
        print('Skipping extra GRPO because the new SFT and short GRPO did not improve enough.',flush=True)
    best=max((r for r in summary if r['eligible_for_submission']),key=lambda r:r['overall'])
    print('\nFINAL VALIDATION COMPARISON',flush=True)
    for row in summary:prev.show_score(row['experiment'],row)
    print('Selected:',best['experiment'],flush=True)
    write_json(ROOT/'best.json',best)
    final=ROOT/'submission_final.csv'
    if best is old_best:
        shutil.copyfile(OLD/'submission_refined.csv',final)
        shutil.copyfile(OLD/'submission_refined.jsonl',final.with_suffix('.jsonl'))
        command=f'python project2_refine.py predict --adapter {best["adapter"]} --style {STYLE} --data test.csv --output {final}'
    else:
        stage('final_predict',['predict','--adapter',best['adapter'],'--data','test.csv','--output',final],[final,final.with_suffix('.jsonl')])
        command=f'python project2_optimize_v2.py predict --adapter {best["adapter"]} --data test.csv --output {final}'
    submission,sample=prev.rows(final),prev.rows('sample_submission.csv')
    assert len(submission)==len(sample)==600 and list(submission[0])==['id','answer']
    assert [r['id'] for r in submission]==[r['id'] for r in sample] and len({r['id'] for r in submission})==600
    assert all(str(int(r['answer']))==r['answer'] for r in submission)
    (ROOT/'inference_command.txt').write_text(command+'\n',encoding='utf-8')
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    fig,ax=plt.subplots(figsize=(12,5));x=list(range(len(summary)))
    for k,offset in zip(('overall','easy','medium','hard'),(-.27,-.09,.09,.27)):
        ax.bar([i+offset for i in x],[100*r[k] for r in summary],width=.17,label=k)
    ax.set_xticks(x,[r['experiment'] for r in summary],rotation=25,ha='right');ax.set_ylim(0,100)
    ax.set_ylabel('Validation accuracy (%)');ax.legend();fig.tight_layout();fig.savefig(ROOT/'accuracy_comparison.png',dpi=160);plt.close(fig)
    for history in ROOT.glob('*/history.json'):
        points=[(r['step'],r['reward']) for r in read_json(history) if 'reward' in r and 'step' in r]
        if points:
            fig,ax=plt.subplots(figsize=(8,4));x,y=zip(*points);ax.plot(x,y);ax.set_xlabel('Optimizer step');ax.set_ylabel('Mean sampled reward')
            ax.set_title(history.parent.name);ax.grid(alpha=.3);fig.tight_layout();fig.savefig(history.parent/'reward.png',dpi=160);plt.close(fig)
    with zipfile.ZipFile('optimize_v2_artifacts.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for folder in [ROOT,OLD/'sft',OLD/'grpo']:
            for p in folder.rglob('*'):
                if p.is_file() and not p.name.endswith('.done'):z.write(p)
        for p in ['project2_optimize_v2.py','project2_refine.py','baseline.py','reward.py','requirements.txt',
                  OLD/'summary.csv',OLD/'best.json',OLD/'sft_validation.csv',OLD/'sft_validation.jsonl',
                  OLD/'grpo_validation.csv',OLD/'grpo_validation.jsonl']:
            if Path(p).is_file():z.write(p)
    print('Submission verified: 600 rows, 2 columns. Backup ready: optimize_v2_artifacts.zip',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True);sub.add_parser('all')
    for mode in ('sft','grpo','predict'):
        q=sub.add_parser(mode);q.add_argument('--adapter',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
        if mode=='grpo':
            q.add_argument('--steps',type=int,required=True);q.add_argument('--lr',type=float,required=True)
            q.add_argument('--reward',choices=('exact','graded'),required=True);q.add_argument('--seed',type=int,default=42)
        if mode=='predict':q.add_argument('--data',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='all':main()
    elif a.mode=='predict':
        a.style=STYLE;prev.predict(a)
    else:{'sft':sft,'grpo':grpo}[a.mode](a)
