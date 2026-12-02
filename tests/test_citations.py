"""引用校验与摘要降级。"""

from __future__ import annotations

from packages.summarize.citations import (
    has_overlap,
    numbers_consistent,
    strip_citation_marks,
    validate_citations,
)

SOURCES = {
    1: "LangGraph 支持检查点与持久化状态，适合长流程编排，生产环境可以与 Postgres 结合保存每个超级步骤的快照。",
    2: "AutoGen 0.4 之后分为 core 与 agentchat 两层，代码执行默认在容器内隔离，官方提示本地执行器不适合生产环境。",
}


def test_validate_keeps_supported_sentence():
    answer = "LangGraph 支持检查点与持久化状态，适合长流程编排[1]。"
    kept, problems = validate_citations(answer, SOURCES)
    assert kept == answer
    assert problems == []


def test_validate_drops_sentence_with_unknown_id():
    answer = "LangGraph 支持检查点[9]。"
    kept, problems = validate_citations(answer, SOURCES)
    assert kept == ""
    assert any("不存在" in p for p in problems)


def test_validate_drops_sentence_without_citation():
    answer = "这是一句没有引用的话。另一句有引用：AutoGen 代码执行默认在容器内隔离[2]。"
    kept, problems = validate_citations(answer, SOURCES)
    assert "没有引用" not in kept
    assert "容器内隔离" in kept
    assert any("缺少引用" in p for p in problems)


def test_validate_drops_unrelated_sentence():
    answer = "成都小微企业社保补贴每人每年六千元[1]。"
    kept, problems = validate_citations(answer, SOURCES)
    assert kept == ""
    assert any("支撑不足" in p or "数字" in p for p in problems)


def test_numbers_must_exist_in_source():
    assert numbers_consistent("补贴期限 12 个月[1]", SOURCES[2]) is False
    assert numbers_consistent("分为 core 与 agentchat 两层[2]", SOURCES[2]) is True
    # 引用编号本身不能参与数字校验
    assert numbers_consistent("LangGraph 支持检查点[1]", SOURCES[1]) is True


def test_has_overlap_threshold():
    assert has_overlap("LangGraph 支持检查点与持久化状态", SOURCES[1], 0.35)
    assert not has_overlap("完全无关的一句话内容", SOURCES[1], 0.35)


def test_strip_citation_marks():
    assert strip_citation_marks("结论[1]。补充[2]。") == "结论。补充。"
