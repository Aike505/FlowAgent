# flowagent/schemas/analysis.py
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union

class AnalysisRequest(BaseModel):
    query: str = Field("请选择年龄在 20–40 岁 之间的乘客，给出该年龄段乘客的 平均票价。", description="用户的自然语言查询", 
        example="请选择年龄在 20–40 岁 之间的乘客，给出该年龄段乘客的 平均票价。"
    )
    table_id: str = Field("test_ave", description="数据库表ID，用于查询数据", example="test_ave")
    workspaceId: str = Field("test_inner_001", description="流程的工作区ID，将作为 Redis 的 Key")
    # data: List[Dict[str, Any]] = Field( ..., description="JSON格式的表格数据 (List of Records)", 
    #     example=[{"Age": 22, "Fare": 7.25}, {"Age": 35, "Fare": 53.1},{"Age": 20, "Fare": 10.25}, {"Age": 32, "Fare": 33.1}]
    # )
    # table_name: str = Field("uploaded_data", description="数据表名称，用于DSL内部引用")

class AnalysisResponse(BaseModel):
    status: str = Field(..., description="执行状态: success 或 error")
    dsl_code: Optional[str] = Field(None, description="生成的DSL代码，用于调试")
    trace: Optional[Dict] = None

    legacy_dag: Optional[Dict[str, Any]] = None # 适配旧平台的 DAG 描述
    result_data: Optional[Union[List[Dict[str, Any]], Dict[str, Any], Any]] = Field(
        None, description="内部算子执行后的计算结果"
    )
    error_message: Optional[str] = Field(None, description="错误信息")

class CompileRequest(BaseModel):
    dsl_code: str = Field(..., description="待编译的 DSL 代码文本")

class CompileResponse(BaseModel):
    status: str = Field(..., description="success 或 error")
    legacy_dag: Optional[Dict[str, Any]] = Field(None, description="刷新后的 DAG 结构")
    error_message: Optional[str] = None

class ExecuteDSLRequest(BaseModel):
    dsl_code: str = Field(..., description="待执行的 DSL 代码")
    # data: List[Dict[str, Any]] = Field( ..., description="JSON格式的表格数据 (List of Records)", 
    #     example=[{"Age": 22, "Fare": 7.25}, {"Age": 35, "Fare": 53.1},{"Age": 20, "Fare": 10.25}, {"Age": 32, "Fare": 33.1}]
    # )
    # table_name: str = Field("uploaded_data", description="表名")

class DAGExecuteRequest(BaseModel):
    legacy_dag: Dict[str, Any] = Field(..., description="包含算子和连接关系的 DAG JSON")
    data: List[Dict[str, Any]] = Field( ..., description="JSON格式的表格数据 (List of Records)", 
        example=[{"Age": 22, "Fare": 7.25}, {"Age": 35, "Fare": 53.1},{"Age": 20, "Fare": 10.25}, {"Age": 32, "Fare": 33.1}]
    )
    table_name: str = Field("uploaded_data", description="数据源名称，需与 DAG 中的 dataSource 对应")

class SaveDagRequest(BaseModel):
    # workspaceId 作为 Redis 的 Key
    workspaceId: str = Field("test_inner_001", description="流程的工作区ID，将作为 Redis 的 Key")
        # 接收上一步生成的 clean DAG 中的 nodes 列表
    legacy_dag: Dict[str, List[Dict[str, Any]]] = Field(
        ..., 
        description="包含 nodes 数组的 DAG 对象，例如 { 'nodes': [...] }"
    )
    userDefinedOperatorId: Optional[str] = Field(66, description="如果有，将注入到 nodeDescription 中")
