"""One native agent per process, using its own installed Python environment."""
import asyncio
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import types
import uuid

from .kernel_guard import decode_feedback, error_feedback

ROOT = Path(__file__).resolve().parents[3]


class ModelCallBudgetExceeded(BaseException):
    """Escape upstream generic exception/retry loops; persist as a failed task."""


class AuditedChat:
    def __init__(self, model, payload):
        from openai import AsyncOpenAI
        self.model = model
        self.client = AsyncOpenAI(api_key=model["api_key"], base_url=model["base_url"], timeout=120, max_retries=2)
        self.directory = Path(payload["details_dir"]) / "model_calls" / payload["task_id"]
        self.directory.mkdir(parents=True, exist_ok=True)
        self.task_id = payload["task_id"]
        self.max_model_calls = int(payload.get("max_model_calls", 30))
        self.usage = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                      "embedding_calls": 0, "embedding_items": 0, "tool_calls": 0}

    async def call(self, messages, stage, **extra):
        if self.usage["llm_calls"] >= self.max_model_calls:
            raise ModelCallBudgetExceeded(f"Per-task model-call budget exhausted: {self.max_model_calls}")
        params = {"model": self.model["model"], "temperature": self.model["temperature"],
                  "extra_body": {"enable_thinking": self.model["enable_thinking"]}, **extra}
        call_id = uuid.uuid4().hex
        request = {"call_id": call_id, "task_id": self.task_id, "stage": stage,
                   "model": self.model["model"], "messages": messages,
                   "parameters": {k: v for k, v in params.items() if k != "model"}}
        prompt = json.dumps(messages, ensure_ascii=False)
        request.update(prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(), prompt_chars=len(prompt))
        path = self.directory / (call_id + ".request.json")
        path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        response = {"call_id": call_id, "task_id": self.task_id,
                    "request_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.usage["llm_calls"] += 1
        try:
            result = await self.client.chat.completions.create(messages=messages, **params)
            usage = result.usage.model_dump() if result.usage else {}
            self.usage["input_tokens"] += int(usage.get("prompt_tokens") or 0)
            self.usage["output_tokens"] += int(usage.get("completion_tokens") or 0)
            self.usage["total_tokens"] += int(usage.get("total_tokens") or 0)
            response.update(status="completed", content=result.choices[0].message.content, usage=usage,
                            completion=result.model_dump())
            return result
        except Exception as exc:
            response.update(status="request_failed", error={"type": type(exc).__name__, "message": str(exc)})
            raise
        finally:
            path.with_name(call_id + ".response.json").write_text(
                json.dumps(response, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def extract_answer(text, answer_names):
    matches = re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]\r\n]*)\]", str(text))
    if matches:
        # Keep all tags, including conflicting duplicates for the shared evaluator.
        return "\n".join("@" + name + "[" + value + "]" for name, value in matches)
    # DI final task can return the typed scalar envelope rather than tagged text.
    try:
        envelope = json.loads(text)
    except (ValueError, TypeError):
        return ""
    if not isinstance(envelope, dict) or envelope.get("policy") != "typed_scalar_feedback_v1":
        return ""
    tags = []
    def visit(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in answer_names and isinstance(child, (str, int, float, bool)):
                    tags.append("@" + key + "[" + str(child) + "]")
                elif isinstance(child, (list, dict)):
                    visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)
    visit(envelope.get("outputs", []))
    return "\n".join(tags)


def collect_di_answer_outputs(tasks, answer_names):
    """Bind declared outputs from executed successful tasks, never plan context.

    Later successful producers supersede earlier ones for the same answer slot;
    conflicting duplicates within one producer remain visible to the evaluator.
    """
    bound = {}
    producers = {}
    for task in tasks:
        if not task.is_finished or not task.is_success:
            continue
        text = extract_answer(task.result, answer_names)
        grouped = {}
        for name, value in re.findall(r"@([A-Za-z_][A-Za-z0-9_]*)\[([^\[\]\r\n]*)\]", text):
            if name in answer_names:
                grouped.setdefault(name, []).append("@" + name + "[" + value + "]")
        for name, values in grouped.items():
            bound[name] = values
            producers[name] = task.task_id
    return "\n".join(value for name in answer_names for value in bound.get(name, [])), producers


class ToolEvidence:
    def __init__(self, payload, chat):
        self.payload = payload
        self.chat = chat
        self.marker = "__FLOWAGENT_SCALAR_" + uuid.uuid4().hex + ":"
        self.rows = []
        self.prefix = ("from experiments.baselines.native_agents.kernel_guard import install as _fa_install\n"
                       + "_fa_install(" + repr(self.marker) + ", " + repr(payload["columns"]) + ", "
                       + repr(payload["answer_names"]) + ")\n")

    def record(self, code, raw, public, success):
        self.chat.usage["tool_calls"] += 1
        self.rows.append({"code": code, "raw_output": raw, "public_feedback": public, "success": success})
        path = Path(self.payload["evidence_dir"]) / "tools.json"
        path.write_text(json.dumps(self.rows, ensure_ascii=False, indent=2), encoding="utf-8")


def configure_kernel(payload):
    # Explicitly use the worker environment, rather than the user's default python3 kernel.
    data = Path(payload["workspace"]) / "jupyter"
    spec = data / "kernels" / "python3"
    spec.mkdir(parents=True)
    (spec / "kernel.json").write_text(json.dumps({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "FlowAgent native baseline", "language": "python"}), encoding="utf-8")
    os.environ["JUPYTER_PATH"] = str(data) + os.pathsep + os.environ.get("JUPYTER_PATH", "")


async def run_ifa(payload, chat, tools):
    source = ROOT / "experiments/baselines/external" / "ifa" / "InfiAgent-DABench-Reproduction"
    pipeline = source / "InfiAgent" / "pipeline"
    sys.path.insert(0, str(pipeline / "src"))
    from infiagent.llm.base_llm import BaseLLM
    from infiagent.schemas import BaseCompletion, Message, RoleType, AgentFinish
    from infiagent.agent.react import AsyncReactAgent
    from infiagent.conversation_sessions import CodeInterpreterSession
    from infiagent.tools.code_sandbox import python_code_sandbox as sandbox
    from infiagent.utils import AGENT_FAILED_CN, AGENT_FAILED_EN
    from jupyter_client import KernelManager

    class UnifiedIFAClient(BaseLLM):
        @classmethod
        async def create(cls, config_data):
            return cls(model_name=chat.model["model"], params={})

        async def async_completion(self, prompt, **kwargs):
            try:
                response = await chat.call([{"role": "user", "content": prompt}], "ifa_react")
                return BaseCompletion(state="success", content=response.choices[0].message.content or "")
            except Exception as exc:
                return BaseCompletion(state="error", content=type(exc).__name__)

    module = types.ModuleType("flowagent_unified_ifa")
    module.UnifiedIFAClient = UnifiedIFAClient
    sys.modules[module.__name__] = module
    config = (source / "reproduction_configs" / "react_agent_openai_compatible_qwen.yaml").read_text(encoding="utf-8")
    config = config.replace("module_name: langchain_openai_client", "module_name: flowagent_unified_ifa")
    config = config.replace("class_name: LangChainOpenAIClient", "class_name: UnifiedIFAClient")
    config = config.replace("config: configs/tool_configs/async_python_code_sandbox.yaml",
                            "config: " + (pipeline / "configs/tool_configs/async_python_code_sandbox.yaml").as_posix())
    path = Path(payload["workspace"]) / "agent.yaml"
    path.write_text(config, encoding="utf-8")
    managers = []
    old_execute = sandbox.AsyncPythonSandBoxTool._execute_code

    def start_kernel(self):
        manager = KernelManager(kernel_name="python3")
        manager.start_kernel(cwd=payload["workspace"])
        client = manager.blocking_client()
        client.start_channels()
        client.wait_for_ready(timeout=60)
        managers.append((manager, client))
        return client

    async def sync(self, file):
        return str(Path(file).resolve())

    def execute(client, code):
        response = old_execute(client, tools.prefix + code)
        if response._type == sandbox._Type.FAIL and not response.raw_output:
            response._type = sandbox._Type.SUCCESS
        success = response._type == sandbox._Type.SUCCESS
        public = decode_feedback(response.raw_output, tools.marker) if success else error_feedback("PythonExecutionError")
        tools.record(code, response.raw_output, public, success)
        return sandbox.PythonSandBoxToolResponse(public, response._type)

    sandbox.AsyncPythonSandBoxTool._start_kernel = start_kernel
    sandbox.AsyncPythonSandBoxTool.sync_to_sandbox = sync
    sandbox.AsyncPythonSandBoxTool._execute_code = staticmethod(execute)
    # Capture only a native AgentFinish, never an intermediate observation or action.
    final = []
    old_thought = AsyncReactAgent._single_round_thought
    async def thought(self, *args, **kwargs):
        response = await old_thought(self, *args, **kwargs)
        if isinstance(response, AgentFinish):
            final.append(response.formatted_output)
        return response
    AsyncReactAgent._single_round_thought = thought
    responses = []
    try:
        session = await CodeInterpreterSession.create(model_name=chat.model["model"], config_path=str(path))
        for name in payload["files"]:
            await session.upload_to_sandbox(str(Path(payload["workspace"]) / name))
        async for response in session.chat([Message(RoleType.User, payload["prompt"])]):
            responses.append(response.output_text)
    finally:
        for manager, client in managers:
            try:
                manager.shutdown_kernel(now=True)
            finally:
                client.stop_channels()
    (Path(payload["evidence_dir"]) / "react.json").write_text(json.dumps(responses, ensure_ascii=False, indent=2), encoding="utf-8")
    text = final[-1] if final else ""
    if any(failure.strip() in text for failure in (AGENT_FAILED_CN, AGENT_FAILED_EN)):
        raise RuntimeError("IFA model failure")
    if not final:
        raise RuntimeError("IFA reached its iteration limit without AgentFinish")
    return text, bool(tools.rows and tools.rows[-1]["success"])


async def run_di(payload, chat, tools):
    source = ROOT / "experiments/baselines/external" / "di" / "DataInterpreter-DABench-Reproduction" / "MetaGPT-DABench-2024"
    sys.path.insert(0, str(source))
    from metagpt.utils.yaml_model import YamlModel
    original_read_yaml = YamlModel.read_yaml.__func__
    def read_yaml(cls, path, encoding="utf-8"):
        data = original_read_yaml(cls, path, encoding=encoding) or {}
        if Path(path).name == "config2.yaml":
            # Initialize from the shared model even when no personal DI YAML exists.
            data["llm"] = {"api_type": "openai", "api_key": chat.model["api_key"],
                           "base_url": chat.model["base_url"], "model": chat.model["model"],
                           "temperature": chat.model["temperature"]}
        return data
    YamlModel.read_yaml = classmethod(read_yaml)
    from metagpt.config2 import config
    from metagpt.configs.llm_config import LLMType
    from metagpt.provider.openai_api import OpenAILLM
    from metagpt.actions.di.execute_nb_code import ExecuteNbCode
    from metagpt.actions.di import write_analysis_code
    from metagpt.roles.di.data_interpreter import DataInterpreter
    import nbformat

    write_analysis_code.INTERPRETER_SYSTEM_MSG += (
        "\nReturn executable Python only, with no bare answer tags or trailing Markdown. "
        "@name[value] is answer data, not Python syntax. Use emit_metric('exact_output_name', value). "
        "Use the filenames listed under Local input files exactly, including extensions."
    )

    config.llm.api_type = LLMType.OPENAI
    config.llm.api_key = chat.model["api_key"]
    config.llm.base_url = chat.model["base_url"]
    config.llm.model = chat.model["model"]
    config.llm.temperature = chat.model["temperature"]
    config.repair_llm_output = False

    async def completion(self, messages, timeout=None):
        return await chat.call(messages, "di_completion")

    async def stream(self, messages, timeout=None):
        response = await completion(self, messages)
        return response.choices[0].message.content or ""

    async def function(self, messages, timeout=None, **kwargs):
        return await chat.call(self.format_msg(messages), "di_function", **kwargs)

    OpenAILLM._achat_completion = completion
    OpenAILLM._achat_completion_stream = stream
    OpenAILLM._achat_completion_function = function
    original_run = ExecuteNbCode.run

    def parse_outputs(self, outputs, keep_len=2000):
        raw = "\n".join(str(out.get("text") or out.get("data", {}).get("text/plain", "")) for out in outputs)
        errors = [out for out in outputs if out.get("output_type") == "error"]
        public = error_feedback(errors[-1].get("ename", "PythonExecutionError"), errors[-1].get("evalue", "")) if errors else decode_feedback(raw, tools.marker)
        tools.record(self.nb.cells[-1].source.removeprefix(tools.prefix), outputs, public, not errors)
        return not errors, public

    async def guarded_run(self, code, language="python"):
        return await original_run(self, tools.prefix + code if language == "python" else code, language=language)

    ExecuteNbCode.parse_outputs = parse_outputs
    ExecuteNbCode.run = guarded_run
    # Markdown instructions must not bypass the execution-feedback policy.
    agent = DataInterpreter(config=config)
    try:
        result = await agent.run(payload["prompt"])
        tasks = agent.planner.plan.tasks
        text, producers = collect_di_answer_outputs(tasks, payload["answer_names"])
        (Path(payload["evidence_dir"]) / "answer_producers.json").write_text(
            json.dumps(producers, ensure_ascii=False, indent=2), encoding="utf-8")
        completed = bool(tasks) and all(task.is_finished and task.is_success for task in tasks)
        (Path(payload["evidence_dir"]) / "raw_result.txt").write_text(str(result), encoding="utf-8")
        return text, completed
    finally:
        (Path(payload["evidence_dir"]) / "plan.json").write_text(agent.planner.plan.model_dump_json(indent=2), encoding="utf-8")
        nbformat.write(agent.execute_code.nb, str(Path(payload["evidence_dir"]) / "code.ipynb"))
        await agent.execute_code.terminate()


async def execute(payload, model):
    configure_kernel(payload)
    chat = AuditedChat(model, payload)
    tools = ToolEvidence(payload, chat)
    output = {"status": "error", "execution_success": False}
    try:
        text, execution_success = await (run_ifa if payload["method"] == "ifa" else run_di)(payload, chat, tools)
        answer = extract_answer(text, payload["answer_names"])
        output.update(final_result=text, execution_success=execution_success)
        if not answer:
            raise RuntimeError("Final answer has no valid tagged or named scalar output")
        if not execution_success:
            raise RuntimeError("Final task has no successful local execution")
        output.update(status="success", answer=answer)
    except (Exception, ModelCallBudgetExceeded) as exc:
        output.update(error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        output["usage"] = chat.usage
        packages = {}
        for name in ("pandas", "numpy", "scipy", "scikit-learn", "openai"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        output["runtime"] = {"python": sys.version.split()[0], "packages": packages}
        await chat.client.close()
    return output


def main():
    request, response = map(Path, sys.argv[1:3])
    payload = json.loads(request.read_text(encoding="utf-8"))
    model = json.loads(os.environ.pop("FLOWAGENT_NATIVE_LLM"))
    try:
        result = asyncio.run(execute(payload, model))
    except Exception as exc:
        result = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    response.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
