"""Use upstream DI with a separate, offline notebook per case."""
import ast
import asyncio
import json
import os
import sys
import uuid
from pathlib import Path
from unittest.mock import patch
from dotenv import load_dotenv
from experiments.runners import infiagent_external as ext
from experiments.runners.score_infiagent_external import score

WORK = Path(__file__).resolve().parents[2]
DATA = WORK / "data/raw"
OUT = ext.ROOT / "outputs/evaluations/di_isolated"
IMAGE = os.getenv("DI_IMAGE", "sha256:54fab39602a4e4c5bf569d583aa1ee35121a75ece9731a2168ac9916d5993332")
LIMIT, PARALLEL = 257, 4
# Ship only the upstream pure helper. Never expose MetaGPT configuration to the notebook.
if not ext.REPRO["di"].is_dir():
    raise SystemExit("Set DI_ROOT to the adapted MetaGPT checkout. See baselines/README.md")
source = (ext.REPRO['di'] / 'metagpt/tools/libs/data_preprocess.py').read_text(encoding='utf8')
helper = next(f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name=='get_column_info')
module = "import json, pandas as pd\n" + ast.get_source_segment(source,helper)
KERNEL = "from pathlib import Path\np=Path('/tmp/metagpt/tools/libs/data_preprocess.py')\np.parent.mkdir(parents=True)\np.write_text(" + repr(module) + ")\n" + """
import json,sys,nbformat
from nbclient import NotebookClient
nb = nbformat.v4.new_notebook()
client = NotebookClient(nb, timeout=600, allow_errors=True, kernel_name='python3')
with client.setup_kernel():
    for line in sys.stdin:
        cell = nbformat.v4.new_code_cell(json.loads(line))
        nb.cells.append(cell)
        client.execute_cell(cell, len(nb.cells)-1)
        print(json.dumps([o for o in cell.outputs if o.output_type in ('stream','execute_result','error')]),flush=True)
"""


class Notebook:
    def __init__(self, path):
        self.name = 'di-' + uuid.uuid4().hex
        self.path = path
        self.proc = None

    async def cell(self, code):
        if self.proc is None:
            self.proc = await asyncio.create_subprocess_exec(
                'docker','run','--rm','-i','--name',self.name,'--network','none',
                '--cap-drop','ALL','--security-opt','no-new-privileges','--read-only',
                '--user','65534:65534','--cpus','1','--memory','2g','--pids-limit','128',
                '--tmpfs','/tmp:rw,nosuid,size=512m','-w','/tmp','-e','HOME=/tmp',
                '-e','OPENBLAS_NUM_THREADS=1','-e','MPLBACKEND=Agg',
                '--mount',f'type=bind,src={self.path},dst=/data/{self.path.name},readonly',
                '--entrypoint','python',IMAGE,'-Bu','-c',KERNEL,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,limit=8*1024*1024)
        self.proc.stdin.write(json.dumps(code).encode()+b'\n')
        await self.proc.stdin.drain()
        data = await asyncio.wait_for(self.proc.stdout.readline(), 640)
        if not data:
            raise RuntimeError("Docker notebook exited before cell response")
        return json.loads(data)

    async def close(self):
        if self.proc is None:
            return
        self.proc.stdin.close()
        try:
            await asyncio.wait_for(self.proc.wait(), 10)
        except asyncio.TimeoutError:
            kill = await asyncio.create_subprocess_exec('docker','kill',self.name)
            await kill.wait()
        self.proc = None


def setup():
    load_dotenv(WORK/'.env',override=False)
    sys.path.insert(0,str(ext.REPRO['di']))
    from metagpt.utils.yaml_model import YamlModel
    cfg = dict(api_type='openai',model=os.environ['LLM_MODEL'],base_url=os.environ['LLM_BASE_URL'],
               api_key=os.environ['LLM_API_KEY'],temperature=0.0,stream=False)
    with patch.object(YamlModel, 'read_yaml', return_value={'llm':cfg}):
        from metagpt.roles.di.data_interpreter import DataInterpreter
    from metagpt.actions.di.execute_nb_code import ExecuteNbCode
    from metagpt.provider.openai_api import OpenAILLM
    from metagpt.config2 import config
    assert config.llm.model==cfg['model'] and config.llm.base_url==cfg['base_url']
    import contextvars
    active = contextvars.ContextVar('active')
    original = OpenAILLM._cons_kwargs

    def kwargs(self,*args,**kw):
        params = original(self,*args,**kw)
        assert params['model']==cfg['model'] and params['temperature']==0
        params['extra_body']={'chat_template_kwargs':{'enable_thinking':False}}
        return params

    OpenAILLM._cons_kwargs = kwargs
    completion = OpenAILLM.acompletion_text

    async def nonstream(self,messages,stream=False,**kw):
        return await completion(self,messages,stream=False,**kw)

    OpenAILLM.acompletion_text = nonstream
    from openai.resources.chat.completions import AsyncCompletions
    create = AsyncCompletions.create

    async def logged(self,*args,**kw):
        trace = active.get()[1]
        clients.get().add(self._client)
        record = dict(messages=kw.get('messages'),model=kw.get('model'),temperature=kw.get('temperature'))
        trace.append(record)
        response = await create(self,*args,**kw)
        record['response'] = response.model_dump()
        return response

    AsyncCompletions.create = logged

    async def run_cell(self,code,language='python'):
        book, trace = active.get()
        if language=='markdown':
            return code,True
        outputs = await book.cell(code)
        success, text = self.parse_outputs(outputs)
        trace.append(dict(code=code,output=text,success=success))
        return text,success

    async def terminate(self):
        await active.get()[0].close()

    ExecuteNbCode.run = run_cell
    ExecuteNbCode.terminate = terminate
    clients = contextvars.ContextVar('clients')
    invoke = ext.adapter('di', async_di=True)

    sys.path.insert(0,str(ext.REPRO['di']/'examples/di/InfiAgent-DABench'))
    from DABench import reformat
    import threading
    lock = threading.Lock()
    done = 0

    async def process(row):
        nonlocal done
        path = row['csv_path']
        book, trace = Notebook(path), []
        token = active.set((book,trace))
        client_token = clients.set(set())
        try:
            raw = await invoke(dict(row,csv_path='/data/'+path.name))
            public = row['public_task']
            question, sep, fmt = public['instruction'].partition('\n\nAnswer format:\n')
            if not sep or not raw.strip():
                raise ValueError('Missing public format or notebook output')
            raw_tags, missing = ext.extract_final_tags(raw,public['output'])
            trace.append(dict(stage='before_reformat',raw=raw,raw_tags=raw_tags,missing=missing))
            formatted = await reformat(question.split('\n\nConstraints:\n')[0],fmt,raw)
            if 'Answer{{' in formatted:
                formatted = formatted.split('Answer{{')[1].split('}}')[0].strip()
            trace.append(dict(stage='after_reformat',formatted=formatted))
            return formatted
        finally:
            try:
                await book.close()
                await asyncio.gather(*(client.close() for client in clients.get()))
            finally:
                clients.reset(client_token)
                active.reset(token)
            (OUT/'details'/(row['id']+'.trace.json')).write_text(json.dumps(trace,ensure_ascii=False),encoding='utf8')
            with lock:
                done += 1
                print('completed',row['id'],len(trace),flush=True)
                print(''+json.dumps(dict(phase='inference',step=done,of=LIMIT,unit='tasks')),flush=True)
    ext.adapter = lambda method: lambda row: asyncio.run(process(row))
    return DataInterpreter


async def check(row):
    book=Notebook(row['csv_path'])
    try:
        result = await book.cell("from metagpt.tools.libs.data_preprocess import get_column_info; import pandas as pd; print(get_column_info(pd.DataFrame(dict(x=[4]))))")
        assert "'Numeric': ['x']" in result[0]['text'], result
        print(result)

    finally:
        await book.close()


if __name__=='__main__':
    import hashlib
    bench = ext.InfiAgentBenchmark({'data_root':DATA})
    manifest = json.loads((ext.ROOT/'experiments/configs/infiagent_direct_o_50.json').read_bytes())
    assert hashlib.sha256(Path(bench.run_data_path).read_bytes()).hexdigest()==manifest['questions_sha256']
    ids = [t.task_id for t in bench.load_tasks('dev')]
    assert len(ids)==len(set(ids))==LIMIT
    if '--verify-inputs' in sys.argv:
        rows=ext.select_tasks(DATA,ids)
        assert all(row['csv_path'].is_file() and '\n\nAnswer format:\n' in row['public_task']['instruction'] for row in rows)
        print(len(rows),'verified')
        sys.exit(0)
    actor=setup()
    if '--check' in sys.argv:
        print(type(actor()).__name__)
        asyncio.run(check(ext.select_tasks(DATA,ids[:1])[0]))
    else:
        print(''+json.dumps(dict(phase='setup',step=1,of=1,unit='tasks')))
        ext.run('di',OUT.name,ids,DATA,OUT.parent,PARALLEL)
        summary=score(OUT,DATA)
        print(summary)
        print(''+json.dumps(dict(phase='evaluation',step=1,of=1,unit='tasks',m={'abq':summary['strict_ABQ']})))
