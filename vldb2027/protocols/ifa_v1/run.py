"""DABench dev: native InfiAgent ReAct with a persistent per-task Docker Python process."""
import asyncio, hashlib, json, logging, subprocess, sys, uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from dotenv import dotenv_values
from .compat import parse, final_tags
import argparse
ROOT = Path(__file__).resolve().parents[2]
from openai import OpenAI, BadRequestError
from benchmarks.load_datasets import create_benchmark
from experiments.runners.schemas import ResultSpec

sys.path.insert(0, str((ROOT/'baselines/ifa/InfiAgent-DABench-Reproduction/InfiAgent/pipeline/src').resolve()))
from infiagent.agent.react.async_react_agent import AsyncReactAgent
from infiagent.prompt import ZeroShotReactPrompt
from infiagent.llm.base_llm import BaseLLM

image=json.loads((ROOT/"configs/main/parrot.json").read_bytes())["execution"]["image"]

# Only the container interpreter receives this program. No generated code runs in the controller.
worker=r"""
import ast,contextlib,io,json,sys,traceback
ns={'__name__':'__main__'}
for line in sys.stdin:
    buf=io.StringIO()
    with contextlib.redirect_stdout(buf),contextlib.redirect_stderr(buf):
        try:
            tree=ast.parse(json.loads(line))
            last=tree.body.pop() if tree.body and isinstance(tree.body[-1],ast.Expr) else None
            exec(compile(tree,'<cell>','exec'),ns)
            if last:
                value=eval(compile(ast.Expression(last.value),'<cell>','eval'),ns)
                if value is not None: print(repr(value))
        except BaseException:
            print('STDERR')
            traceback.print_exc()
    print(json.dumps(buf.getvalue()[:20000]),flush=True)
"""

class Box:
    description='this tool can help to run python script with python code as input'
    def __init__(self,src):
        self.src=src
        self.name='ifa-'+uuid.uuid4().hex
        self.cells=[]
    async def start(self):
        self.proc=await asyncio.create_subprocess_exec(
            'docker','run','--rm','-i','--name',self.name,'--network=none','--read-only',
            '--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=96',
            '--user=65534:65534','--memory=2g','--cpus=1','--tmpfs=/tmp:rw,size=256m,mode=1777',
            '--workdir=/tmp','-e','HOME=/tmp','-e','OPENBLAS_NUM_THREADS=1',
            '--mount',f'type=bind,src={self.src},dst=/{self.src.name},readonly',
            '--entrypoint','python',image,'-u','-c',worker,
            stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,limit=300000)
        if await self.call('import os; assert os.getuid()==65534 and os.listdir("/sys/class/net")==["lo"]; _probe=42'):
            raise RuntimeError("Docker network or uid mismatch")
        if (await self.call('print(_probe); del _probe')).strip()!='42':
            raise RuntimeError("Docker isolation probe failed")
    async def call(self,code):
        self.proc.stdin.write((json.dumps(code)+'\n').encode())
        await self.proc.stdin.drain()
        line=await asyncio.wait_for(self.proc.stdout.readline(),60)
        if not line: raise RuntimeError('Docker interpreter exited')
        result=json.loads(line)
        assert isinstance(result,str)
        return result
    async def async_run(self,block):
        code=block.strip().removeprefix(chr(96)*3+'python').removesuffix(chr(96)*3)
        text=await self.call(code)
        self.cells.append(dict(code=code,text=text))
        return SimpleNamespace(output_text=text)
    async def close(self):
        self.proc.stdin.close()
        try: await asyncio.wait_for(self.proc.wait(),3)
        except asyncio.TimeoutError:
            subprocess.run(['docker','rm','-f',self.name],timeout=20,check=True)
            await self.proc.wait()

class Agent(AsyncReactAgent):
    def _parse_output(self, raw, is_cn=False):
        native = super()._parse_output
        try:
            result, mode = parse(raw, lambda text: native(text, is_cn))
        except Exception as exc:
            self.llm.calls[-1]["parse"] = str(exc) if type(exc) is ValueError else type(exc).__name__
            raise
        self.llm.calls[-1]["parse"] = mode
        if mode == "finish":
            self.terminal = raw
        return result


    def get_plugin_tool_async_function(self):
        return {'python_code_sandbox':self.plugins_map['python_code_sandbox'].async_run}

class ServiceFailure(BaseException): pass

class Client(BaseLLM):
    async def async_completion(self,prompt):
        try:
            reply=client.chat.completions.create(model=self.model_name,temperature=0,
                messages=[dict(role='user',content=prompt)],extra_body={'enable_thinking':False})
            text=reply.choices[0].message.content or ''
            self.calls.append(dict(prompt=prompt,text=text,usage=reply.usage.model_dump() if reply.usage else {}))
            return SimpleNamespace(state='completed',content=text)
        except BadRequestError as e:
            if 'context length' in str(e).lower(): raise ContextLimit()
            raise ServiceFailure('Bad model request') from e
        except Exception as e:
            raise ServiceFailure('Model service unavailable') from e

class ContextLimit(BaseException): pass

async def solve(t):
    src=Path(t.inputs[0].uri).resolve()
    if not (src.parent==(bench.run_data_path.parent/'da-dev-tables').resolve() and src.suffix=='.csv'):
        raise ValueError('Unexpected input')
    if hashlib.sha256(src.read_bytes()).hexdigest()!=t.inputs[0].sha256:
        raise ValueError('Input digest mismatch')
    box=Box(src)
    agent=Agent(prompt_template=ZeroShotReactPrompt())
    agent.llm=Client(model,{})
    agent.llm.calls=[]
    agent.add_plugin('python_code_sandbox',box)
    meta=t.metadata
    instruction=(f"User uploaded the following files: /{src.name}\n\n{meta['source_question']}\n\n"
                 f"Constraints:\n{meta['source_constraints']}\n\nAnswer format:\n{meta['source_format']}")
    outputs=[]
    error=None
    try:
        await box.start()
        try:
            async for response in agent._chat(instruction):
                outputs.append(response.output_text)
        except ContextLimit:
            error='context_limit'
        except Exception as exc:
            if isinstance(exc.__cause__,asyncio.TimeoutError):error='cell_timeout'
            else:raise
    finally:
        if hasattr(box,'proc'):await box.close()
    answer = final_tags(getattr(agent, "terminal", ""), meta["source_format"], box.cells) if not error else ""
    return dict(task_id=t.task_id,status='success' if answer else 'error',answer=answer,
                error=error or (None if answer else 'missing_tags'),calls=agent.llm.calls,cells=box.cells,outputs=outputs)

def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,default=str),encoding="utf8")
    temp.replace(path)

def one(t):
    path=root/(t.task_id+'.json')
    if not path.exists():save(path,asyncio.run(solve(t)))
    row=json.loads(path.read_bytes())
    assert row['task_id']==t.task_id
    return row

def main():
    global client, model, root, bench
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data-root",type=Path,default=ROOT/"data/raw")
    cli.add_argument("--env-file",type=Path,default=ROOT/".env")
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--execute",action="store_true")
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--dev-four",action="store_true")
    group.add_argument("--full-257",action="store_true")
    args=cli.parse_args()
    if not __debug__:
        raise RuntimeError("Protocol checks require assertions")
    logging.disable(logging.CRITICAL)
    root=args.output.resolve()
    bench=create_benchmark("infiagent",dict(data_root=str(args.data_root.resolve()),run_dir=str(root)))
    tasks=list(bench.load_tasks("dev"))
    assert len(tasks)==len({t.task_id for t in tasks})==257
    if args.dev_four:
        ids={"infiagent-105","infiagent-0","infiagent-23","infiagent-14"}
        tasks=[t for t in tasks if t.task_id in ids]
        assert len(tasks)==4
    model="qwen3-coder-30b-fp16"
    assert bench.actual_commit()=="3d6c4a70198e0a41fadf539f5b43c88b8c1a2d9c"
    assert image.startswith("sha256:")
    print("InfiAgent Framework / Qwen / compatibility v1",len(tasks),flush=True)
    if not args.execute:
        return
    env=dotenv_values(args.env_file)
    if env.get("LLM_MODEL")!=model or not env.get("LLM_BASE_URL"):
        raise RuntimeError("Check local Qwen deployment settings")
    subprocess.run(["docker","image","inspect",image],check=True,stdout=subprocess.DEVNULL)
    client=OpenAI(base_url=env["LLM_BASE_URL"],api_key=env["LLM_API_KEY"],timeout=420,max_retries=2)
    assert model in [m.id for m in client.models.list().data]
    cfg=dict(protocol="ifa-compat-v1",model=model,revision="unverified",temperature=0,
             thinking=False,image=image,data=bench.run_provenance(tasks),
             tasks=[t.task_id for t in tasks],reformatter=None,
             source=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
             sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [Path(__file__),Path(__file__).with_name("compat.py")]})
    root.mkdir(exist_ok=True,parents=True)
    protocol=root/"protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_bytes())!=cfg:
            raise ValueError("Use a separate output directory for different settings")
    elif any(root.iterdir()):
        raise ValueError("Refusing unmanaged output directory")
    else:
        save(protocol,cfg)
    rows={}
    def observe(row):
        rows[row["task_id"]]=row
        print(row["task_id"],len(row["calls"]),len(row["cells"]),row["status"],flush=True)
    for task in tasks[:3]:
        observe(one(task))
    if args.full_257 and not any(r["answer"] and any("STDERR" not in c["text"] for c in r["cells"])
                                 for r in rows.values()):
        raise RuntimeError("Smoke failed; retained all terminal records")
    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(one,t) for t in tasks[3:]]):
            observe(future.result())
    specs=[s for s in bench.load_eval_specs("dev") if s.task_id in rows]
    results=[ResultSpec("infiagent",s.task_id,"ifa_compat_v1",r["status"],
                       answer=r["answer"],error=r["error"]) for s in specs for r in [rows[s.task_id]]]
    score=bench.evaluate(results,specs)
    items=score["task_metrics"]
    n=len(items)
    sub=sum(t["total_sub_questions"] for t in items)
    assert n==len(tasks)==len(rows)
    assert args.dev_four or sub==456
    metrics=dict(tasks=n,subquestions=sub,abq=sum(t["task_strict_correct"] for t in items)/n,
                 pasq=sum(t["correct_sub_questions"]/t["total_sub_questions"] for t in items)/n,
                 uasq=sum(t["correct_sub_questions"] for t in items)/sub,
                 calls=sum(len(r["calls"]) for r in rows.values()),
                 tokens=sum(c["usage"].get("total_tokens",0) for r in rows.values() for c in r["calls"]),
                 reformat_calls=0)
    for name,record in [("official",score),("summary",metrics)]:
        path=root/(name+".json")
        if path.exists():
            if json.loads(path.read_bytes())!=record:
                raise ValueError("Saved score mismatch")
        else:
            save(path,record)
    print(metrics)


if __name__=="__main__":
    main()
