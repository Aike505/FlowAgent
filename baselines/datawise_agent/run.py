"""Run upstream DatawiseAgent in process with a private kernel gateway per task."""
import asyncio, concurrent.futures, json, os, sys, tempfile, uuid, traceback
from pathlib import Path
import docker, yaml
from docker.models.containers import ContainerCollection
from dotenv import dotenv_values
from fastapi import UploadFile
from experiments.runners import infiagent_external as ext
from experiments.runners.score_infiagent_external import score

home = Path(__file__).resolve().parents[2]
data = home / "data/raw"
root = home / "outputs/evaluations"
vendor = ext.REPRO["datawise"]
if not vendor.is_dir():
    raise SystemExit("Set DATAWISE_ROOT to the DatawiseAgent checkout. See baselines/README.md")
from contextvars import ContextVar
case = ContextVar("case")
bench = ext.InfiAgentBenchmark({"data_root":data})
ids = [t.task_id for t in bench.load_tasks("dev")]
assert len(set(ids)) == len(ids) == 257
parallel = 4

def report(phase, step=1, **metrics):
    print("" + json.dumps(dict(phase=phase,step=step,of=len(ids) if phase=="inference" else 1,unit="tasks",m=metrics)),flush=True)

import subprocess, socketserver, threading

STREAM = """
import socket, os, select
s = socket.create_connection(('localhost',8888),timeout=3)
s.settimeout(None)
while True:
    ready, _, _ = select.select([0,s],[],[])
    if 0 in ready:
        data = os.read(0,65536)
        if not data: break
        s.sendall(data)
    if s in ready:
        data = s.recv(65536)
        if not data: break
        view = memoryview(data)
        while view: view = view[os.write(1,view):]
"""

class Relay(socketserver.BaseRequestHandler):
    def handle(self):
        with subprocess.Popen(["docker","exec","-i",self.server.cid,"python","-c",STREAM],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, bufsize=0) as proc:
            def upload():
                try:
                    while data := self.request.recv(65536):
                        view = memoryview(data)
                        while view: view = view[proc.stdin.write(view):]
                except (OSError,ValueError):
                    pass
                finally:
                    proc.stdin.close()
            threading.Thread(target=upload,daemon=True).start()
            try:
                while data := proc.stdout.read(65536):
                    self.request.sendall(data)
            except OSError:
                pass
            finally:
                if proc.poll() is None:
                    proc.terminate()


class Gateway:
    def __init__(self, container):
        self.container = container
        self.server = socketserver.ThreadingTCPServer(("localhost",0),Relay)
        self.server.daemon_threads = True
        self.server.cid = container.id
        self.ports = {"8888/tcp":[{"HostPort":self.server.server_address[1]}]}
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def __getattr__(self,name):
        return getattr(self.container,name)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        try:
            self.container.remove(force=True)
        except docker.errors.NotFound:
            pass

def workspace_tree(self):
    """Windows equivalent of tree -Fsh -I '__pycache__|*.pyc' ./."""
    lines = ["./"]
    dirs = files = 0

    def visit(folder, prefix):
        nonlocal dirs, files
        entries = sorted((p for p in folder.iterdir()
                          if not p.name.startswith(".") and p.name != "__pycache__"
                          and not p.name.endswith(".pyc") and not p.is_symlink()
                          and p.resolve().is_relative_to(self.root_dir.resolve())),
                         key=lambda p: p.name.casefold())
        for i, path in enumerate(entries):
            last = i == len(entries)-1
            size = path.stat().st_size
            for unit in ("", "K", "M", "G", "T"):
                if size < 1024:
                    break
                size /= 1024
            directory = path.is_dir()
            lines.append(prefix + ("└── " if last else "├── ") +
                         f"[{size:.3g}{unit}] {path.name}" + ("/" if directory else ""))
            if directory:
                dirs += 1
                visit(path, prefix + ("    " if last else "│   "))
            else:
                files += 1

    visit(self.root_dir, "")
    return "\n".join(lines + ["", f"{dirs} directories, {files} files", ""])


async def main():
    cfg = {**dotenv_values(home / ".env"), **os.environ}
    model = cfg["LLM_MODEL"]
    os.environ.update(OPENAI_API_KEY=cfg["LLM_API_KEY"],OPENAI_BASE_URL=cfg["LLM_BASE_URL"],LLM_MODEL=model)
    sys.path.insert(0,str(vendor))
    os.chdir(vendor)
    work = Path(tempfile.mkdtemp(prefix="dw-")).resolve()
    conf = dict(llm=dict(model=model,temperature=0.),code_executor=dict(use_docker=True,use_proxy=False,use_gpu=False),
                log=dict(users_log_path=str(work/"users"),sessions_log_path=str(work/"sessions")))
    config = work/"config.yaml"
    config.write_text(yaml.safe_dump(conf),encoding="utf8")
    os.environ["CUSTOM_CONFIG"]=str(config)
    from datawiseagent.memory.files import FileSystem
    if os.name == "nt":
        FileSystem.fetch_workspace_status = workspace_tree
    from datawiseagent.agents.datawise_agent import llm_config,code_executor_config
    from datawiseagent.management.manager import DatawiseAgentManager
    from datawiseagent.llms.openai import async_openai_client
    assert llm_config["model"]==model and llm_config["temperature"]==0 and code_executor_config["use_docker"]
    create = async_openai_client.chat.completions.create
    async def matched(**kw):
        assert kw["model"]==model
        kw["temperature"]=0
        kw.setdefault("extra_body",{})["chat_template_kwargs"]={"enable_thinking":False}
        response=await create(**kw)
        with (work/"calls.jsonl").open("a",encoding="utf8") as h:
            print(json.dumps(dict(task_id=case.get(),request=kw,response=response.model_dump()),default=str),file=h)
        return response
    async_openai_client.chat.completions.create=matched
    client=docker.from_env()
    gateways={}
    original=ContainerCollection.run
    def isolated(self,image,*args,**kw):
        assert len(kw["volumes"])==1
        image = os.getenv("DATAWISE_IMAGE", image)
        assert Path(next(iter(kw["volumes"]))).resolve().is_relative_to(work/"users")
        kw["environment"]={k:v for k,v in kw["environment"].items() if k in ("TOKEN","LOGGING_CONFIG","KERNELGATEWAYAPP_IP")}
        kw.pop("publish_all_ports",None)
        kw.update(network="none",mem_limit="2g",pids_limit=192,nano_cpus=1000000000, use_config_proxy=False)
        gateway=Gateway(original(self,image,*args,**kw))
        gateways[case.get()]=gateway
        return gateway
    ContainerCollection.run=isolated
    loop=asyncio.get_running_loop()
    class OfflineManager(DatawiseAgentManager):
        async def broadcast_session_update(self, user_id, session_id, session_content):
            if self.get_websockets(user_id, session_id):
                await super().broadcast_session_update(user_id, session_id, session_content)

    done=0
    async def task(row):
        nonlocal done
        case.set(row["id"])
        manager=OfflineManager()
        agent=manager.get_agent(manager.create_user(row["id"]))
        sid=None
        try:
            sid=await agent.create_new_session(session_name=row["id"])
            path=row["csv_path"]
            with path.open("rb") as f:
                await agent.process_uploaded_files(sid,[UploadFile(file=f,filename=path.name)])
            query=row["public_task"]["instruction"]+"\n\nCSV 文件 "+path.name+" 已上传。请直接使用它，不要联网。"
            _,response=await agent.chat(sid,query)
            return ext.normalize_agent_response(response)
        except Exception:
            traceback.print_exc()
            raise
        finally:
            if sid is not None:
                try:
                    await asyncio.wait_for(agent.sessions[sid].code_executor.stop(), 10)
                except Exception:
                    traceback.print_exc()
            gateway=gateways.pop(row["id"],None)
            if gateway:
                await asyncio.to_thread(gateway.close)
            done+=1
            report("inference",done)
    def invoke(row):
        return asyncio.run_coroutine_threadsafe(asyncio.wait_for(task(row),600),loop).result()
    ext.adapter=lambda method:invoke
    try:
        report("setup")
        report("inference",0)
        out=await asyncio.to_thread(ext.run,"datawise","dw_isolated",ids,data,root,parallel)
        summary=score(out,data)
        print(summary)
        report("evaluation",abq=summary["strict_ABQ"])
    finally:
        await async_openai_client.close()
        for gateway in gateways.values():
            gateway.close()
        import shutil
        shutil.copytree(work,root/"dw_trace",ignore=shutil.ignore_patterns("users", "config.yaml", ".env"))
        print("Workspace",work)

if __name__=="__main__":
    asyncio.run(main())

