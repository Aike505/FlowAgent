"""
验证唯一层次化 FlowDSL 文法的加载、正例及反例。
测试检查语法与基础 AST 转换，不依赖模型、算子库或运行数据。
"""

from pathlib import Path

import pytest
from lark import Lark
from lark.exceptions import UnexpectedInput

from flowagent.core.dsl import grammar
from flowagent.core.execution.ast_builder import ASTBuilder


@pytest.fixture(scope="module")
def parser():
    return Lark(grammar.DSL_GRAMMAR, start="start", parser="lalr")


def test_grammar_loaded_from_lark_file():
    path = Path(grammar.__file__).with_name("grammar") / "flowdsl.lark"
    assert grammar.DSL_GRAMMAR == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("program", [
    """
    analysis row_count {
        flow summarize(df) {
            t1 = op count_rows(df=df)
            return {result: t1.out_1}
        }
        main {
            r1 = run summarize(df=contract.table)
            return {result: r1.result}
        }
    }
    """,
    """
    analysis multiple_flows {
        flow prepare(df) {
            t1 = op arbitrary_operator(df=df, value=[1, 2])
            t2 = op other_operator(df=t1.out_1)
            return {out: t2.out_1, original: t1.out_1}
        }
        flow summarize(df) {
            t1 = op arbitrary_operator(df=df, options={flag: true})
            return {result: t1.out_1}
        }
        main {
            r1 = run prepare(df=contract.table)
            r2 = run summarize(df=r1.out)
            return {result: r2.result}
        }
    }
    """,
    "analysis compact { flow f(df) { t1 = op a(df=df)t2 = op b(df=t1.out_1) return {out: t2.out_1} } main { r1 = run f(df=contract.table) } }",
])
def test_flowdsl_syntax(parser, program):
    parser.parse(program)


@pytest.mark.parametrize("program", [
    "flow example(df) { t1 = op arbitrary_operator(df=df) return {out: t1.out_1} }",
    "flow legacy { t1 = op arbitrary_operator(value=1) }",
    "flow first { t1 = op a() } flow second { use first t2 = op b() }",
    "analysis broken { flow f(df) { t1 = op a(df=df return {out: t1.out_1} } main { r1 = run f(df=contract.table) } }",
    "analysis broken { flow f(df) { t1 = run other(df=df) return {out: t1.out_1} } main { r1 = run f(df=contract.table) } }",
    "analysis broken { flow f(df) { t1 = op a(df=df) return t1.out_1 } main { r1 = run f(df=contract.table) } }",
    "analysis broken { flow f(df) { t1 = op a(df=df) return {out: t1.out_1} } }",
    "analysis broken { flow f(df) { op a(df=df) return {} } main { r1 = run f(df=contract.table) } }",
    "analysis broken { flow f(df) { t1 = op a(df=df) return {out: t1.out_1} } main { run f(df=contract.table) } }",
    "analysis broken { flow f() { t1 = op a(value=(1, 2)) return {out: t1.out_1} } main { r1 = run f() } }",
    "analysis broken { flow f() { t1 = op a(value=(1)) return {out: t1.out_1} } main { r1 = run f() } }",
    "analysis broken { flow f() { t1 = op a(value=()) return {out: t1.out_1} } main { r1 = run f() } }",
])
def test_invalid_syntax_rejected(parser, program):
    with pytest.raises(UnexpectedInput):
        parser.parse(program)


def test_empty_containers_and_explicit_null():
    parser = Lark(grammar.DSL_GRAMMAR, start="start", parser="lalr", transformer=ASTBuilder())
    ast = parser.parse("""
    analysis values {
        flow f() {
            t1 = op a(values=[], options={}, mixed=[null, {x: []}])
            t2 = op b()
            return {out: t2.out_1}
        }
        main {
            r1 = run f()
            return {out: r1.out}
        }
    }
    """)
    flow = ast["flows"]["f"]
    assert flow["params"] == []
    assert flow["ops"][0]["args"] == {"values": [], "options": {}, "mixed": [None, {"x": []}]}
    assert flow["ops"][1]["args"] == {}
    assert ast["main"]["statements"][0]["args"] == {}
