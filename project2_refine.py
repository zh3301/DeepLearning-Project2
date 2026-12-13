import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

from baseline import load_base, CAP
from reward import messages as original_messages, parse_answer, arithmetic_reward, INVALID

ROOT = Path('refine_v1')
SEED = 42
RANK = 14
SFT_EPOCHS = 2
GRPO_STEPS = 200
PROMPTS = ('steps', 'examples')


def messages(expression, style):
    if style == 'original':
        return original_messages(expression)
    instruction = ('Calculate the integer expression. Evaluate parentheses first, then multiplication, '
                   'then addition or subtraction. For two-digit multiplication, split one factor into '
                   'tens and ones and add the partial products. Use brief working when needed. '
                   'End with a separate line containing FINAL: followed by the integer answer.')
    if style == 'examples':
        instruction += ('\nExamples:\n'
                        '54 + 5 * 9\n5 * 9 = 45\n54 + 45 = 99\nFINAL: 99\n\n'
                        '(36 - 17) * 4\n36 - 17 = 19\n19 * 4 = 76\nFINAL: 76\n\n'
                        '76 * 92 - 36\n76 * 90 = 6840\n76 * 2 = 152\n6840 + 152 = 6992\n6992 - 36 = 6956\nFINAL: 6956\n'
                        'Now solve the new expression. Use only one FINAL line in your response.')
    elif style != 'steps':
        raise ValueError(style)
    return [{'role': 'user', 'content': f'{instruction}\nExpression: {expression}'}]


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def score(path):
    labels = rows('validation.csv')
    predictions = rows(path)
    by_id = {r['id']: int(r['answer']) for r in predictions}
    assert len(labels) == len(predictions) == len(by_id) == 300
    assert set(by_id) == {r['id'] for r in labels}
    result = {}
    for level in ('overall', 'easy', 'medium', 'hard'):
        subset = [r for r in labels if level == 'overall' or r['difficulty'] == level]
        result[level] = sum(by_id[r['id']] == int(r['answer']) for r in subset) / len(subset)
    result['invalid'] = sum(v == INVALID for v in by_id.values())
    return result


def show_score(name, metrics):
    print(name + ' | ' + ' | '.join(f'{k}: {metrics[k]:.2%}' for k in ('overall', 'easy', 'medium', 'hard'))
          + f' | invalid: {metrics["invalid"]}', flush=True)


def adapter_model(source=None):
    from peft import LoraConfig, PeftModel, get_peft_model
    model, tok, bf16 = load_base()
    if source:
        model = PeftModel.from_pretrained(model, str(source), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=RANK, lora_alpha=2*RANK,
                                                target_modules=['q_proj', 'v_proj'], lora_dropout=0.0, bias='none'))
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert 'lora_' in name, name
            param.data = param.data.float()
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < n <= CAP, n
    print(f'Trainable parameters: {n:,}', flush=True)
    return model, tok, bf16, n


def save_training(trainer, tok, output, start, n, extra):
    import torch
    output = Path(output)
    trainer.save_model(str(output/'adapter'))
    tok.save_pretrained(str(output/'adapter'))
    write_json(output/'history.json', trainer.state.log_history)
    write_json(output/'stats.json', dict(trainable_parameters=n, seconds=time.monotonic()-start,
               peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
               gpu=torch.cuda.get_device_name(), seed=SEED, **extra))
    print((output/'stats.json').read_text(), flush=True)


def sft(a):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments, set_seed
    set_seed(SEED)
    model, tok, bf16, n = adapter_model()
    model.config.use_cache = False
    data = rows('train.csv')
    assert len(data) == 1800 and all(r['id'].startswith('train_') for r in data)
    examples = []
    for r in data:
        prompt = tok.apply_chat_template(messages(r['expression'], a.style), tokenize=False, add_generation_prompt=True)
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
        return {k: torch.tensor(v, dtype=torch.long) for k,v in
                [('input_ids', ids), ('labels', labels), ('attention_mask', mask)]}

    cfg = TrainingArguments(output_dir=str(a.output), num_train_epochs=SFT_EPOCHS,
        per_device_train_batch_size=2, gradient_accumulation_steps=8, learning_rate=2e-4,
        warmup_ratio=0.05, lr_scheduler_type='cosine', fp16=not bf16, bf16=bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant':False},
        logging_steps=10, save_strategy='no', report_to='none', disable_tqdm=True,
        seed=SEED, data_seed=SEED, remove_unused_columns=False, label_names=['labels'])
    trainer = Trainer(model=model, args=cfg, train_dataset=Dataset.from_list(examples), data_collator=collate)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    save_training(trainer, tok, a.output, start, n, dict(method='SFT', rank=RANK, epochs=SFT_EPOCHS,
                  lr=2e-4, prompt=a.style, training_rows=len(data), targets='provided final answers only'))


def grpo(a):
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOConfig, GRPOTrainer
    set_seed(SEED)
    model, tok, bf16, n = adapter_model(a.adapter)
    data = rows('train.csv')
    assert len(data) == 1800 and all(r['id'].startswith('train_') for r in data)
    rng = random.Random(SEED)
    easy = [r for r in data if r['difficulty'] == 'easy']
    selected = [r for r in data if r['difficulty'] in ('medium','hard')] + rng.sample(easy, 200)
    rng.shuffle(selected)
    ds = Dataset.from_list([{'prompt':messages(r['expression'],a.style),'answer':int(r['answer'])} for r in selected])
    assert all(len(tok.apply_chat_template(x['prompt'], tokenize=True, add_generation_prompt=True)) <= 384 for x in ds)
    cfg = GRPOConfig(output_dir=str(a.output), max_steps=a.steps,
        per_device_train_batch_size=2, gradient_accumulation_steps=4, num_generations=8,
        max_prompt_length=384, max_completion_length=128, learning_rate=1e-4,
        temperature=1.0, top_p=1.0, top_k=None, beta=0.01, loss_type='grpo', num_iterations=1,
        fp16=not bf16, bf16=bf16, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False}, use_vllm=False, logging_steps=5,
        save_strategy='no', report_to='none', remove_unused_columns=False, seed=SEED, disable_tqdm=True)
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok, reward_funcs=arithmetic_reward, train_dataset=ds)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train()
    save_training(trainer, tok, a.output, start, n, dict(method='GRPO', steps=a.steps, lr=1e-4,
                  group_size=8, temperature=1.0, beta=0.01, prompt=a.style, training_rows=len(selected),
                  max_completion_length=128, initial_adapter=str(a.adapter)))


def predict(a):
    import torch
    from peft import PeftModel
    model, tok, _ = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    data = rows(a.data)
    preds, traces = [], []
    for i in range(0,len(data),8):
        batch = data[i:i+8]
        prompts = [tok.apply_chat_template(messages(r['expression'],a.style), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                       pad_token_id=tok.pad_token_id, use_cache=True)
        texts = tok.batch_decode(generated[:,inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        for r,t in zip(batch,texts):
            answer = parse_answer(t)
            preds.append({'id':r['id'],'answer':answer})
            traces.append({'id':r['id'],'completion':t,'prediction':answer})
        if (i//8+1)%20 == 0:
            print(f'Generated {min(i+8,len(data))}/{len(data)}', flush=True)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['id','answer']);writer.writeheader();writer.writerows(preds)
    out.with_suffix('.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in traces),encoding='utf-8')
    if Path(a.data).name == 'validation.csv':
        show_score(str(out),score(out))


def stage(name, args, expected):
    marker = ROOT/(name+'.done')
    if marker.exists() and all(Path(p).is_file() for p in expected):
        print(f'Reusing completed stage: {name}', flush=True)
        return
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), *map(str,args)]
    print('\nStarting '+name+'\n'+' '.join(cmd), flush=True)
    with (ROOT/(name+'.log')).open('w',encoding='utf-8') as log:
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, bufsize=1) as proc:
            for line in proc.stdout:
                log.write(line); log.flush(); print(line,end='',flush=True)
            if proc.wait() != 0:
                raise RuntimeError(f'{name} failed; see {ROOT/(name+".log")}')
    assert all(Path(p).is_file() for p in expected), name
    marker.write_text('completed\n',encoding='utf-8')


def train_stage(name, mode, style, source=None, steps=GRPO_STEPS):
    out=ROOT/name
    args=[mode,'--style',style,'--output',out]
    if source:
        args += ['--adapter',source,'--steps',steps]
    stage(name,args,[out/'adapter/adapter_model.safetensors',out/'stats.json',out/'history.json'])
    return out/'adapter'


def validation_stage(name, adapter, style):
    path=ROOT/(name+'_validation.csv')
    stage(name+'_eval',['predict','--adapter',adapter,'--style',style,'--data','validation.csv','--output',path],
          [path,path.with_suffix('.jsonl')])
    return path,score(path)


def main():
    import matplotlib.pyplot as plt
    ROOT.mkdir(exist_ok=True)
    for p in ['baseline.py','reward.py','requirements.txt','train.csv','validation.csv','test.csv','sample_submission.csv',
              'exp4/adapter/adapter_model.safetensors','exp4_validation.csv','submission_selected.csv','best_model.json']:
        assert Path(p).is_file(), f'Missing {p}; run in the existing project directory.'
    assert read_json('best_model.json')['adapter']=='exp4/adapter'
    summary=[]; candidates=[]

    def add(name, adapter, style, path, metrics, eligible, stats=None):
        row=dict(experiment=name, adapter=str(adapter), prompt=style, validation_file=str(path),
                 eligible_for_submission=eligible, **metrics)
        if stats:
            row.update(training_seconds=stats['seconds'], trainable_parameters=stats['trainable_parameters'])
        summary.append(row); show_score(name,metrics)
        if eligible:
            candidates.append(row)
        write_json(ROOT/'summary.json',summary)
        return row

    exp4=Path('exp4/adapter')
    original=add('Exp4 original',exp4,'original','exp4_validation.csv',score('exp4_validation.csv'),True,read_json('exp4/stats.json'))
    screens=[]
    for style in PROMPTS:
        path,metrics=validation_stage('exp4_'+style,exp4,style)
        screens.append(add('Exp5 prompt '+style,exp4,style,path,metrics,True))
    chosen=max(screens,key=lambda x:x['overall'])
    style=chosen['prompt']
    print(f'Chosen reasoning prompt: {style}',flush=True)
    if max(candidates,key=lambda x:x['overall'])['overall'] < 0.98:
        sft_adapter=train_stage('sft','sft',style)
        path,metrics=validation_stage('sft',sft_adapter,style)
        sft_row=add('Exp6 SFT only',sft_adapter,style,path,metrics,False,read_json(ROOT/'sft/stats.json'))
        grpo_adapter=train_stage('grpo','grpo',style,sft_adapter)
        path,metrics=validation_stage('grpo',grpo_adapter,style)
        grpo_row=add('Exp7 SFT + GRPO',grpo_adapter,style,path,metrics,True,read_json(ROOT/'grpo/stats.json'))
        if grpo_row['overall'] >= max(original['overall'],chosen['overall'],sft_row['overall']) + 0.01 and grpo_row['overall'] < 0.98:
            extra_adapter=train_stage('grpo_extra','grpo',style,grpo_adapter,steps=150)
            path,metrics=validation_stage('grpo_extra',extra_adapter,style)
            add('Exp8 extra GRPO',extra_adapter,style,path,metrics,True,read_json(ROOT/'grpo_extra/stats.json'))
        elif grpo_row['overall'] < max(original['overall'],chosen['overall']):
            direct=train_stage('grpo_exp4','grpo',style,exp4,steps=150)
            path,metrics=validation_stage('grpo_exp4',direct,style)
            add('Exp8 GRPO from Exp4',direct,style,path,metrics,True,read_json(ROOT/'grpo_exp4/stats.json'))
    best=max(candidates,key=lambda x:x['overall'])
    write_json(ROOT/'best.json',best)
    print('\nFINAL VALIDATION COMPARISON',flush=True)
    for row in summary: show_score(row['experiment'],row)
    print('Selected:',best['experiment'],flush=True)
    final=ROOT/'submission_refined.csv'
    if best['experiment']=='Exp4 original':
        shutil.copyfile('submission_selected.csv',final)
        if Path('submission_selected.jsonl').exists(): shutil.copyfile('submission_selected.jsonl',final.with_suffix('.jsonl'))
        command=f'python baseline.py predict --adapter exp4/adapter --data test.csv --output {final}'
    else:
        stage('final_predict',['predict','--adapter',best['adapter'],'--style',best['prompt'],'--data','test.csv','--output',final],
              [final,final.with_suffix('.jsonl')])
        command=f'python project2_refine.py predict --adapter {best["adapter"]} --style {best["prompt"]} --data test.csv --output {final}'
    submission=rows(final); sample=rows('sample_submission.csv')
    assert len(submission)==len(sample)==600 and list(submission[0])==['id','answer']
    assert [r['id'] for r in submission]==[r['id'] for r in sample] and len({r['id'] for r in submission})==600
    assert all(str(int(r['answer']))==r['answer'] for r in submission)
    (ROOT/'inference_command.txt').write_text(command+'\n',encoding='utf-8')
    print('Submission format verified: 600 rows, 2 columns.',flush=True)
    keys=list(dict.fromkeys(k for row in summary for k in row))
    with (ROOT/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(summary)
    fig,ax=plt.subplots(figsize=(11,5)); x=list(range(len(summary)))
    for k,offset in zip(('overall','easy','medium','hard'),(-.27,-.09,.09,.27)):
        ax.bar([i+offset for i in x],[100*r[k] for r in summary],width=.17,label=k)
    ax.set_xticks(x,[r['experiment'] for r in summary],rotation=30,ha='right');ax.set_ylim(0,100)
    ax.set_ylabel('Validation accuracy (%)');ax.legend();fig.tight_layout();fig.savefig(ROOT/'accuracy_comparison.png',dpi=180);plt.close(fig)
    for history in ROOT.glob('*/history.json'):
        points=[(r['step'],r['reward']) for r in read_json(history) if 'reward' in r and 'step' in r]
        if points:
            fig,ax=plt.subplots(figsize=(8,4));x,y=zip(*points);ax.plot(x,y);ax.set_xlabel('Optimizer step')
            ax.set_ylabel('Mean sampled reward');ax.set_title(history.parent.name);ax.grid(alpha=.3)
            fig.tight_layout();fig.savefig(history.parent/'reward.png',dpi=180);plt.close(fig)
    archive=Path('refine_artifacts.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.rglob('*'):
            if p.is_file() and not p.name.endswith('.done'): z.write(p)
        for p in ['project2_refine.py','baseline.py','reward.py','requirements.txt','exp4_validation.csv','exp4_validation.jsonl',
                  'exp4/stats.json','exp4/history.json']:
            if Path(p).is_file(): z.write(p)
        if best['adapter']=='exp4/adapter':
            for p in exp4.rglob('*'):
                if p.is_file(): z.write(p)
    print(f'Backup ready: {archive}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('all')
    for mode in ('sft','grpo','predict'):
        p=sub.add_parser(mode);p.add_argument('--style',choices=('original',*PROMPTS),required=True)
        p.add_argument('--output',type=Path,required=True)
        if mode in ('grpo','predict'):p.add_argument('--adapter',type=Path,required=True)
        if mode=='grpo':p.add_argument('--steps',type=int,default=GRPO_STEPS)
        if mode=='predict':p.add_argument('--data',type=Path,required=True)
    args=parser.parse_args()
    if args.mode=='all':main()
    else:{'sft':sft,'grpo':grpo,'predict':predict}[args.mode](args)
