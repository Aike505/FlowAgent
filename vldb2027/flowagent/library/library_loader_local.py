import importlib.util
import inspect
import pickle
import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from flowagent.utils.logger import logger


LIBRARY_DIR = Path(__file__).resolve().parent
OPERATOR_ROOT_DIR = LIBRARY_DIR / "operator_library"
LIBRARY_CONFIG_FILE = OPERATOR_ROOT_DIR / "config.yaml"
ACTIVE_OPSET_FILE = OPERATOR_ROOT_DIR / "default" / "registry.yaml"


def configured_registry(config_path: Path | None = None) -> Path:
    """从稳定入口选择库；只接受算子目录下的单级库名称。"""
    config = yaml.safe_load(Path(config_path or LIBRARY_CONFIG_FILE).read_text(encoding="utf-8")) or {}
    name = config.get("selected_library")
    if not isinstance(name, str) or not name or name in {".", ".."} or Path(name).name != name or "\\" in name:
        raise ValueError("selected_library must be a single library directory name")
    path = (OPERATOR_ROOT_DIR / name / "registry.yaml").resolve()
    if not path.is_relative_to(OPERATOR_ROOT_DIR.resolve()) or not path.is_file():
        raise ValueError(f"Selected library has no registry: {name}")
    return path


class OperatorContractError(ValueError):
    """Raised when a Card cannot be bound to its Python implementation."""


def _normalize_input_ports(spec: Dict[str, Any]) -> list[Dict[str, Any]]:
    explicit = deepcopy(spec.get("input_ports", []))
    if explicit:
        normalized = []
        for item in explicit:
            if not isinstance(item, dict) or not item.get("name"):
                raise OperatorContractError("input_ports entries require a name")
            normalized.append(
                {
                    "name": str(item["name"]),
                    "data_type": str(item.get("data_type") or item.get("dataType") or "pd.DataFrame"),
                    "required": bool(item.get("required", True)),
                    "description": str(item.get("description") or ""),
                }
            )
        return normalized
    input_type = spec.get("input_type", "dataframe")
    if input_type == "none":
        return []
    if input_type == "dataframe":
        return [
            {
                "name": "df",
                "data_type": "pd.DataFrame",
                "required": True,
                "description": "Input dataframe from an upstream step.",
            }
        ]
    # Compatibility normalization for the V1.1/V1.2 multi-dataframe Cards.
    conventional = {"left", "right", "sample_a", "sample_b", "data", "exclusions"}
    ports = []
    for parameter in spec.get("parameters", []):
        if isinstance(parameter, dict) and parameter.get("name") in conventional:
            ports.append(
                {
                    "name": str(parameter["name"]),
                    "data_type": "pd.DataFrame",
                    "required": not bool(parameter.get("optional", False)),
                    "description": str(parameter.get("description") or ""),
                }
            )
    if not ports:
        raise OperatorContractError(
            "multi_dataframe Card requires explicit named input_ports"
        )
    return ports


def validate_operator_contract(
    logical_name: str,
    card: Dict[str, Any],
    operator_function: Any,
) -> str:
    """Validate named ports/parameters against the callable signature.

    This intentionally does not claim to prove a DataFrame's runtime columns;
    output schemas are checked by operator tests and selective preflight.
    """
    signature = inspect.signature(operator_function)
    implementation = signature.parameters
    accepts_kwargs = any(
        item.kind == inspect.Parameter.VAR_KEYWORD
        for item in implementation.values()
    )
    input_names = [str(item.get("name") or "") for item in card.get("input_ports", [])]
    parameter_names = [
        str(item.get("name") or "")
        for item in card.get("parameter_schema", card.get("parameters", []))
        if isinstance(item, dict) and not item.get("internal")
    ]
    declared = set(input_names) | set(parameter_names)
    if "df" in implementation and card.get("input_type") == "dataframe":
        declared.add("df")
    unknown = sorted(
        name for name in declared if name not in implementation and not accepts_kwargs
    )
    if unknown:
        raise OperatorContractError(
            f"Operator '{logical_name}' Card declares names absent from {signature}: {unknown}"
        )
    uncovered_required = sorted(
        name
        for name, item in implementation.items()
        if item.kind
        not in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
        and item.default is inspect.Parameter.empty
        and name not in declared
    )
    if uncovered_required:
        raise OperatorContractError(
            f"Operator '{logical_name}' implementation {signature} has undeclared required "
            f"inputs: {uncovered_required}"
        )
    output_ports = card.get("returns", {}).get("output_ports", [])
    if not output_ports:
        raise OperatorContractError(f"Operator '{logical_name}' declares no output ports")
    # Validate declared state effects on both cold loading and cache hydration.
    # Cards without an effect remain executable with unknown semantics.
    if card.get("effects") is not None:
        from flowagent.core.semantics.operator_contract import OperatorContract
        OperatorContract.from_card(card)
    card["implementation_signature"] = str(signature)
    card["contract_validation"] = {
        "status": "passed",
        "scope": "call_signature",
        "runtime_output_schema_required": True,
    }
    return str(signature)


def _default_cache_file(registry_path: Path) -> Path:
    path_hash = hashlib.sha256(str(registry_path.resolve()).encode("utf-8")).hexdigest()[:10]
    stem = registry_path.parent.name + "_" + registry_path.stem + "_" + path_hash
    return LIBRARY_DIR / f"operator_cache_{stem}.pkl"


def _registry_signature(registry: Dict[str, Any]) -> str:
    payload = yaml.safe_dump(registry, sort_keys=True, allow_unicode=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _source_signature(root_dir: Path, registry: Dict[str, Any]) -> str:
    hasher = hashlib.sha256()
    for logical_name, spec in sorted(registry.get("operators", {}).items()):
        if spec.get("expose", True) is False:
            continue
        source_path = _resolve_operator_source(root_dir, spec)
        hasher.update(logical_name.encode("utf-8"))
        hasher.update(str(source_path).encode("utf-8"))
        hasher.update(source_path.read_bytes())
    return hasher.hexdigest()


def load_active_registry(registry_path: Path | None = None) -> Dict[str, Any]:
    registry_path = Path(registry_path) if registry_path is not None else configured_registry()
    logger.info(f"[Phase 1] Loading active opset registry: {registry_path}")

    if not registry_path.exists():
        logger.error(f"[Phase 1] Critical Error: Active opset registry not found at {registry_path}")
        return {}

    try:
        with registry_path.open("r", encoding="utf-8") as handle:
            registry = yaml.safe_load(handle) or {}
    except Exception as exc:
        logger.error(f"[Phase 1] Failed to parse active opset registry: {exc}")
        return {}

    if "operators" not in registry:
        logger.error("[Phase 1] Active opset registry must contain 'capability_groups' and 'operators'.")
        return {}

    # 独立构建库已有算子清单但可能没有类别摘要；由真实卡片类别生成路由目录。
    if "capability_groups" not in registry:
        groups = {}
        for name, spec in registry["operators"].items():
            if spec.get("expose", True) is False:
                continue
            category = spec.get("category") or "uncategorized"
            group = groups.setdefault(category, {"description": category, "keywords": [], "supported_operators": []})
            group["supported_operators"].append(name)
        registry["capability_groups"] = groups

    return registry


def _build_category_prompt(capability_groups: Dict[str, Any]) -> str:
    prompt_lines = ["Available Analytical Capability Groups:"]

    for index, (group_name, info) in enumerate(capability_groups.items(), 1):
        desc = info.get("description", "No description available.").strip()
        keywords = info.get("keywords", [])
        supported_ops = info.get("supported_operators", [])

        kw_str = ", ".join(keywords) if keywords else "General"
        ops_str = ", ".join(supported_ops) if supported_ops else "No active operators in this group"

        block = f"{index}. **{group_name}**\n"
        block += f"   - **Capability**: {desc}\n"
        block += f"   - **Keywords**: [{kw_str}]\n"
        block += f"   - **Supported Tools**: [{ops_str}]\n"
        prompt_lines.append(block)

    return "\n".join(prompt_lines)


def load_category_descriptions(root_dir: Path = OPERATOR_ROOT_DIR) -> Tuple[Dict[str, Any], str]:
    registry = load_active_registry(configured_registry())
    if not registry:
        return {}, ""

    capability_groups = registry.get("capability_groups", {})
    category_prompt = _build_category_prompt(capability_groups)
    logger.success(f"[Phase 1] Successfully loaded {len(capability_groups)} analytical capability groups.")
    return capability_groups, category_prompt


def _build_card(logical_name: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    parameters = deepcopy(spec.get("parameters", []))
    returns = deepcopy(spec.get("returns", {}))
    requirements = deepcopy(spec.get("requirements", []))
    tags = deepcopy(spec.get("tags", []))

    input_type = spec.get("input_type", "dataframe")
    input_ports = _normalize_input_ports(spec)
    input_port_names = {item["name"] for item in input_ports}
    parameter_schema = [
        deepcopy(item)
        for item in parameters
        if not isinstance(item, dict) or item.get("name") not in input_port_names
    ]

    # Optional observation metadata, separate from the callable and its execution contract.
    parameter_ports = spec.get("parameter_ports", {})
    parameter_names = {p["name"] for p in parameter_schema if isinstance(p, dict) and "name" in p}
    if not isinstance(parameter_ports, dict) or any(
        key not in parameter_names or not isinstance(port, str) or port not in input_port_names
        for key, port in parameter_ports.items()
    ):
        raise OperatorContractError(f"{logical_name}: invalid parameter_ports mapping")

    return {
        "name": logical_name,
        **({"parameter_ports": dict(parameter_ports)} if parameter_ports else {}),
        **({"column_reads": deepcopy(spec["column_reads"])} if "column_reads" in spec else {}),
        **({"effects": spec["effects"]} if "effects" in spec else {}),
        "category": spec["category"],
        "physical_category": spec["physical_category"],
        "physical_operator": spec["physical_operator"],
        "card_version": str(spec.get("card_version") or "1.3-normalized"),
        "input_type": input_type,
        "output_type": spec.get("output_type", "dataframe"),
        "stage_role": spec.get("stage_role", "both"),
        "description": spec.get("description", ""),
        "parameters": parameters,
        "parameter_schema": parameter_schema,
        "input_ports": input_ports,
        "returns": returns,
        "data_frame_input": input_ports,
        "requirements": requirements,
        "required_fields": deepcopy(spec.get("required_fields", [])),
        "produced_fields": deepcopy(spec.get("produced_fields", [])),
        "plan_rewrite_capabilities": deepcopy(spec.get("plan_rewrite_capabilities", {})),
        "plan_rewrite_outputs": deepcopy(spec.get("plan_rewrite_outputs", {})),
        "preserves_input_fields": spec.get("preserves_input_fields"),
        "constraints": deepcopy(spec.get("constraints", [])),
        "statistical_assumptions": deepcopy(spec.get("statistical_assumptions", [])),
        "tags": tags,
    }


def _resolve_operator_source(root_dir: Path, spec: Dict[str, Any]) -> Path:
    physical_category = spec["physical_category"]
    physical_operator = spec["physical_operator"]

    candidates = [
        root_dir / physical_category / "operators" / f"{physical_operator}.py",
        root_dir / physical_category / f"{physical_operator}.py",
        root_dir / "operators" / f"{physical_operator}.py",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Unable to locate operator source for {physical_category}/{physical_operator}"
    )


def _load_library_from_source(root_dir: Path, registry: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    logger.info("[Phase 2] Loading operators via logical active opset registry...")
    operators_data: Dict[str, Dict[str, Any]] = {}

    for logical_name, spec in registry.get("operators", {}).items():
        if spec.get("expose", True) is False:
            continue

        try:
            py_file = _resolve_operator_source(root_dir, spec)
            with py_file.open("r", encoding="utf-8") as handle:
                source_code = handle.read()

            module_name = f"dynamic_ops.{spec['physical_category']}.{spec['physical_operator']}"
            module_spec = importlib.util.spec_from_file_location(module_name, py_file)
            operator_function = None

            if module_spec and module_spec.loader:
                mod = importlib.util.module_from_spec(module_spec)
                module_spec.loader.exec_module(mod)
                operator_function = getattr(
                    mod,
                    spec["physical_operator"],
                    getattr(mod, "execute", None),
                )

            if operator_function is None:
                logger.warning(f"Failed to load callable for active operator '{logical_name}' from {py_file}")
                continue

            card = _build_card(logical_name, spec)
            validate_operator_contract(logical_name, card, operator_function)
            operators_data[logical_name] = {
                "card": card,
                "function": operator_function,
                "category": spec["category"],
                "physical_category": spec["physical_category"],
                "physical_operator": spec["physical_operator"],
                "source_code": source_code,
            }
        except Exception as exc:
            logger.warning(f"Error loading active operator '{logical_name}': {exc}")

    logger.success(f"[Phase 2] Active opset loaded. Total exposed operators: {len(operators_data)}")
    return operators_data


def _compile_operator(logical_name: str, source_code: str, physical_category: str, physical_operator: str):
    if not source_code:
        return None

    try:
        scope: Dict[str, Any] = {}
        code_obj = compile(
            source_code,
            f"<dynamic_ops.{physical_category}.{physical_operator}>",
            "exec",
        )
        exec(code_obj, scope)
        return scope.get(physical_operator, scope.get("execute"))
    except Exception as exc:
        logger.error(f"Re-hydration failed for {logical_name}: {exc}")
        return None


def load_all_operators_with_cache(
    root_dir: Path,
    registry: Dict[str, Any],
    cache_path: Path | None = None,
) -> Dict[str, Dict[str, Any]]:
    effective_cache = cache_path or _default_cache_file(ACTIVE_OPSET_FILE)
    registry_sig = _registry_signature(registry)
    source_sig = _source_signature(root_dir, registry)

    if effective_cache.exists():
        try:
            with effective_cache.open("rb") as handle:
                cached_data = pickle.load(handle)

            if cached_data.get("__registry_signature__") != registry_sig:
                raise ValueError("Active opset registry changed; cache invalidated.")
            if cached_data.get("__source_signature__") != source_sig:
                raise ValueError("Active operator source changed; cache invalidated.")
            expected_names = {
                str(name)
                for name, spec in registry.get("operators", {}).items()
                if spec.get("expose", True) is not False
            }
            cached_names = set(cached_data.get("operators", {}))
            if cached_names != expected_names:
                missing = sorted(expected_names - cached_names)
                extra = sorted(cached_names - expected_names)
                raise ValueError(
                    "Cached operator set does not match active registry "
                    f"(missing={missing}, extra={extra})"
                )

            logger.info(f"[Phase 3] Cache hit: Hydrating from {effective_cache}")
            hydrated = {}
            for logical_name, info in cached_data["operators"].items():
                func = _compile_operator(
                    logical_name=logical_name,
                    source_code=info.get("source_code", ""),
                    physical_category=info.get("physical_category", "unknown"),
                    physical_operator=info.get("physical_operator", logical_name),
                )
                if func:
                    validate_operator_contract(logical_name, info["card"], func)
                    info["function"] = func
                    hydrated[logical_name] = info
            return hydrated
        except Exception as exc:
            logger.warning(f"[Phase 3] Cache invalid: {exc}. Reloading active opset from source...")

    ops_data = _load_library_from_source(root_dir, registry)
    cacheable = {
        "__registry_signature__": registry_sig,
        "__source_signature__": source_sig,
        "operators": {
            k: {field: value for field, value in info.items() if field != "function"}
            for k, info in ops_data.items()
        },
    }
    try:
        with effective_cache.open("wb") as handle:
            pickle.dump(cacheable, handle)
    except Exception as exc:
        logger.error(f"Failed to save active opset cache: {exc}")

    return ops_data


def load_library(registry_path: Path | None = None):
    logger.info("=" * 60)

    registry_path = Path(registry_path) if registry_path is not None else configured_registry()
    registry = load_active_registry(registry_path)
    if not registry:
        return {}, "", {}

    capability_groups = registry.get("capability_groups", {})
    category_desc = _build_category_prompt(capability_groups)
    # 内置库和候选库复用分类目录；独立库的代码位于各自 operators/。
    source_root = OPERATOR_ROOT_DIR if registry_path.parent.name in {"default", "candidate", "daeval"} else registry_path.parent
    all_operators = load_all_operators_with_cache(source_root, registry, _default_cache_file(registry_path))

    logger.success("[Library] Initialization Complete.")
    logger.info("=" * 60)

    return capability_groups, category_desc, all_operators


if __name__ == "__main__":
    groups, prompt, operators = load_library()
    print("\n[Planner View] Generated Prompt:")
    print(prompt)
    print(f"\n[Executor View] Total Operators Loaded: {len(operators)}")
