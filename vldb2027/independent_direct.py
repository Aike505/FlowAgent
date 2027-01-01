"""Independent Direct Code benchmark with an isolated Docker executor."""
import os,json,time,subprocess,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from dotenv import dotenv_values
from benchmarks.load_datasets import create_benchmark
from baselines.base import RunContext
from baselines.direct_code import DirectCodeMethod
from experiments.runners.schemas import ResultSpec

base=Path(__file__).resolve().parent
root=base/"results/independent-dc-9702f939-staged"
image=json.loads(Path("configs/main/parrot.json").read_bytes())["execution"]["image"]
bench=create_benchmark("infiagent",dict(data_root=str(base/"data/raw"),run_dir=str(root)))
def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,default=str),encoding="utf8")
    temp.replace(path)
def context(folder):
    paths=[folder/name for name in ('workspace','artifacts','traces','prompts','code','logs','details')]
    for d in paths:d.mkdir(parents=True,exist_ok=True)
    return RunContext(folder,*paths)
def stage(tasks,folder):
    from experiments.runners.schemas import InputSpec,TaskSpec
    from shutil import copyfile
    allowed=(bench.run_data_path.parent/'da-dev-tables').resolve()
    result=[]
    for t in tasks:
        inp,=t.inputs
        src=Path(inp.uri).resolve()
        assert src.is_relative_to(allowed) and src.suffix.lower()=='.csv'
        dest=folder/inp.sha256/src.name
        if not dest.exists():
            dest.parent.mkdir(parents=True,exist_ok=True)
            copyfile(src,dest)
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==inp.sha256
        public=InputSpec(inp.name,inp.type,inp.format,inp.path,_uri=dest.resolve().as_posix(),_sha256=inp.sha256)
        result.append(TaskSpec(t.benchmark,t.task_id,t.instruction,(public,),t.output,split=t.split,metadata=t.metadata))
    return result

def main():
    env=dotenv_values(base/".env")
    model=env['LLM_MODEL']
    assert env["LLM_BASE_URL"].rstrip('/')=="http://127.0.0.1:9997/v1" and model=="qwen3-coder-30b-fp16"
    os.environ.update(FA_DIRECT_SANDBOX_IMAGE=image,LLM_BASE_URL=env["LLM_BASE_URL"],LLM_API_KEY=env.get("LLM_API_KEY") or "local",LLM_MODEL=model,LLM_ENABLE_THINKING="false")
    assert image.startswith('sha256:')
    subprocess.run(['docker','image','inspect',image],check=True,stdout=subprocess.DEVNULL)
    tasks=stage(bench.load_tasks("dev"),Path("results/dc-inputs"))
    assert len(tasks)==len({t.task_id for t in tasks})==257
    cfg=dict(model=model,revision='unverified',temperature=0,image=image,method='direct_code',data=bench.actual_commit(),ids=[t.task_id for t in tasks],code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    root.mkdir(exist_ok=True)
    protocol=root/'protocol.json'
    if protocol.exists():assert json.loads(protocol.read_bytes())==cfg
    else:
        assert not any(root.iterdir())
        save(protocol,cfg)
    print('Direct Code 257, Docker, no repair, Qwen3 Coder 30B revision unverified',flush=True)
    def one(t):
        dest=root/t.task_id
        entry=dest/'record.json'
        if entry.exists():return json.loads(entry.read_bytes())
        ctx=context(dest/str(time.time_ns()))
        method=DirectCodeMethod(dict(allow_code_execution=True,temperature=0,execution_timeout_seconds=60))
        v=method.run(t,ctx)
        row=dict(task_id=t.task_id,status=v.status,answer=v.answer,usage=v.usage,error=v.error,attempt=ctx.run_dir.name)
        if any(k in str(v.error).lower() for k in ['connection refused','connection error','docker daemon','error code: 401','error code: 5','error code: 429']):
            raise RuntimeError('Infrastructure error '+t.task_id)
        save(entry,row)
        return row
    rows={}
    def update(row=None,metrics=None):
        if row:rows[row['task_id']]=row
        print('::orx:: '+json.dumps(dict(phase='inference',step=len(rows),of=257,unit='tasks',m=metrics or {})),flush=True)
    update()
    for t in tasks[:3]: update(one(t))
    if not any(r['answer'] for r in rows.values()):raise RuntimeError("No responses in first three tasks")
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(one,t) for t in tasks[3:]]
        try:
            for job in as_completed(jobs):update(job.result())
        finally:
            for j in jobs:j.cancel()
    specs=bench.load_eval_specs('dev')
    results=[ResultSpec('infiagent',s.task_id,'direct_code',r['status'],answer=r['answer'],error=r['error']) for s in specs for r in [rows[s.task_id]]]
    score=bench.evaluate(results,specs)
    save(root/'official.json',score)
    items=score['task_metrics']
    assert len(items)==len(rows)==257 and sum(t['total_sub_questions'] for t in items)==456
    metrics=dict(abq=sum(t['task_strict_correct'] for t in items)/257,pasq=sum(t['correct_sub_questions']/t['total_sub_questions'] for t in items)/257,uasq=sum(t['correct_sub_questions'] for t in items)/456)
    print(metrics,flush=True)
    save(root/'summary.json',metrics)
    update(metrics=metrics)
if __name__=='__main__':main()

