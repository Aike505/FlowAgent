from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from flowagent.schemas.model import LLMConfig, EmbeddingConfig
from typing import List, Union
from threading import Lock
from openai import APIConnectionError
import time
import json
import os
import re
from flowagent.utils.logger import MODEL_OUTPUT_CAPTURE, TASK_ID, logger
from flowagent.utils.model_evidence import EVIDENCE_DIR, begin_request, finish_request

def _response_stage(prompt: str) -> str:
    """Classify model call without ever persisting the prompt."""
    header = str(prompt).lstrip()[:260]
    phase_markers = (
        ("Generate only pandas code.", "pandas_program"),
        ("Use only the following data preparation operators.", "pipeline_generation"),
        ("FlowAgent contract extraction", "contract_extraction"),
        ("FlowAgent state inference", "state_inference"),
        ("FlowAgent information needs", "information_needs"),
        ("分析需求契约规范化", "analysis_contract"),
        ("全局数据分析任务规划", "global_planning"),
        ("数据分析局部能力规划", "local_planning"),
        ("你负责为当前的数据分析步骤选择算子", "operator_selection"),
        ("数据分析算子选择", "operator_selection"),
        ("FlowDSL 文法特化", "grammar_specialization"),
        ("FlowDSL 直接生成", "dsl_generation"),
        ("FlowAgent DSL 编译", "dsl_generation"),
        ("FlowDSL 语义验证", "semantic_validation"),
        ("只返回输出契约要求的最终答案", "answer_extraction"),
        ("执行证据答案绑定", "answer_evidence_selection"),
        ("动态算子参数提取", "dynamic_parameter_binding"),
        ("Global Analysis Planner", "global_planning"),
        ("Expert Operator Selector", "operator_selection"),
        ("FlowDSL Semantic Validator", "semantic_validation"),
    )
    for marker, stage in phase_markers:
        if marker in header:
            return stage
    return "other"

from dotenv import load_dotenv
load_dotenv(override=os.getenv("FA_PORTABLE_API") != "1")

class ModelClient:
    def __init__(self, llm_config: LLMConfig = None, embed_config: EmbeddingConfig = None, *, max_retries: int | None = None):
        # 如果不传参，Pydantic 会自动去读环境变量初始化
        self.llm_conf = llm_config or LLMConfig()
        self.embed_conf = embed_config or EmbeddingConfig()

        # 初始化生成模型
        # Non-standard reasoning parameters are optional for OpenAI-compatible endpoints.
        self._extra = {} if os.getenv("FA_PORTABLE_API") == "1" else {
            "enable_thinking": self.llm_conf.enable_thinking}
        service = json.loads(os.getenv("FA_CHAT_SETTINGS", "{}"))
        if set(service) - {"temperature", "timeout", "max_tokens", "extra_body"}:
            raise ValueError("Unsupported chat settings")
        self._extra = service.pop("extra_body", self._extra)
        self.llm_conf.temperature = service.pop("temperature", self.llm_conf.temperature)
        self._service_settings = service
        self._llm = ChatOpenAI(
            **service,
            api_key=self.llm_conf.api_key,
            base_url=self.llm_conf.base_url,
            model=self.llm_conf.model,
            temperature=self.llm_conf.temperature,
            extra_body=self._extra,
            **({"max_retries": max_retries} if max_retries is not None else {})
        )

        # 初始化嵌入模型 (关键：check_embedding_ctx_length=False)
        self._embed = OpenAIEmbeddings(
            api_key=self.embed_conf.api_key,
            base_url=self.embed_conf.base_url,
            model=self.embed_conf.model,
            check_embedding_ctx_length=False,
            max_retries=0, request_timeout=30
        )
        self._capture_model_output = MODEL_OUTPUT_CAPTURE.get()
        self._run_task_id = TASK_ID.get()
        self._evidence_root = EVIDENCE_DIR.get()
        self._usage_lock = Lock()
        self._usage = {
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "embedding_calls": 0,
            "embedding_items": 0,
        }

    def _log_response_event(self, level: str, fields: dict) -> None:
        # Planner-internal threads may not inherit ContextVars.  Bind to the
        # task that constructed this ModelClient, without affecting other tasks.
        if not self._capture_model_output:
            return
        token = TASK_ID.set(self._run_task_id)
        try:
            logger.log(level, "[LLM_OUTPUT] {}", json.dumps(fields, ensure_ascii=False))
        except Exception:
            # A log sink failure must never turn a valid LLM reply into a failed task.
            pass
        finally:
            TASK_ID.reset(token)

    def call(self, prompt: str) -> str:
        """简单的对话生成"""
        if getattr(self, "call_budget", None) is not None and self.usage_snapshot()["llm_calls"] >= self.call_budget:
            raise ValueError("Generation call budget exhausted")
        evidence = begin_request(prompt, stage=_response_stage(prompt), model=self.llm_conf.model,
                                 root=self._evidence_root, task_id=self._run_task_id,
                                 parameters={**getattr(self, "_service_settings", {}),
                                             "temperature": self.llm_conf.temperature,
                                             "extra_body": self._extra})
        try:
            response = self._llm.invoke(prompt)
            usage = dict(getattr(response, "usage_metadata", None) or {})
            if not usage:
                metadata = dict(getattr(response, "response_metadata", None) or {})
                usage = dict(metadata.get("token_usage", {}) or {})
            input_tokens = int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
            output_tokens = int(
                usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0
            )
            total_tokens = int(
                usage.get("total_tokens", input_tokens + output_tokens) or 0
            )
            with self._usage_lock:
                self._usage["llm_calls"] += 1
                self._usage["input_tokens"] += input_tokens
                self._usage["output_tokens"] += output_tokens
                self._usage["total_tokens"] += total_tokens
            content = response.content
            finish_request(evidence, response=content, usage=usage)
            if self._capture_model_output:
                # Output-only event; raw user prompt and system prompt are never logged.
                snippet = re.sub(r"(?i)(sk-[A-Za-z0-9_-]{10,}|bearer\s+[A-Za-z0-9._-]{10,})",
                                 "<redacted>", str(content))
                snippet = snippet[:900]
                self._log_response_event("INFO", {
                    "model": self.llm_conf.model,
                    "stage": _response_stage(prompt),
                    "response_excerpt": snippet,
                    "response_chars": len(str(content)),
                    "truncated": len(str(content)) > len(snippet),
                    "input_tokens": input_tokens, "output_tokens": output_tokens,
                })
            return content
        except Exception as e:
            finish_request(evidence, error={"type": type(e).__name__, "message": str(e)})
            with self._usage_lock:
                self._usage["llm_calls"] += 1
            self._log_response_event("WARNING", {
                "stage": _response_stage(prompt),
                "model": self.llm_conf.model,
                "status": "request_failed",
                "error_type": type(e).__name__,
            })
            print(f"[Error] LLM: {e}")
            return ""

    def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        """简单的向量生成 (支持单条或列表)"""
        with self._usage_lock:
            self._usage["embedding_calls"] += 1
            self._usage["embedding_items"] += 1 if isinstance(text, str) else len(text)
        evidence = begin_request(json.dumps(text, ensure_ascii=False), stage="embedding",
                                 model=self.embed_conf.model, root=self._evidence_root,
                                 task_id=self._run_task_id)
        for attempt in range(2):
            started=time.monotonic()
            try:
                result=(self._embed.embed_query(text) if isinstance(text,str)
                        else self._embed.embed_documents(text))
            except Exception as error:
                retry=isinstance(error, APIConnectionError) and attempt==0
                with self._usage_lock:
                    for key,value in (("embedding_failed_ms",round(1000*(time.monotonic()-started))),
                                      ("embedding_failures",1),("embedding_retries",int(retry))):
                        self._usage[key]=self._usage.get(key,0)+value
                if retry:
                    time.sleep(0.5)
                    continue
                finish_request(evidence,error={"type":type(error).__name__})
                return []
            with self._usage_lock:
                key="embedding_success_ms"
                self._usage[key]=self._usage.get(key,0)+round(1000*(time.monotonic()-started))
            finish_request(evidence,response=result)
            return result

    def usage_snapshot(self) -> dict:
        """Return run-local counters without prompt contents or credentials."""
        with self._usage_lock:
            return dict(self._usage)

# --- 简单测试 ---
if __name__ == "__main__":
    
    
    client = ModelClient() # 全自动读取配置
    
    print("Chat", client.call("你是谁"))
    print("Embed Dim:", len(client.embed("测试向量")))
