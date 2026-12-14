from app.nodes.output_guard import guard_answer, has_runnable_code, strip_code_blocks
from app.nodes.grade_runner import precheck_code


def test_guard_blocks_runnable_at_l1_l2():
    text = "思路：\n```python\nfor i in range(3):\n    print(i)\n    total += i\n```\n"
    for lv in (1, 2):
        new, hit, reason = guard_answer(text, lv, True)
        assert hit
        assert "print(i)" not in new
    assert has_runnable_code(text)


def test_guard_allows_l3_and_unrestricted():
    text = "```python\nfor i in range(3):\n    print(i)\n    total += i\n```"
    assert guard_answer(text, 3, True)[1] is False
    assert guard_answer(text, 1, False)[1] is False


def test_guard_allows_short_or_incomplete_blocks():
    assert not has_runnable_code("```python\nx = 1\n```")
    assert not has_runnable_code("```python\ndef f(:\n```")
    assert not has_runnable_code("没有代码块")


def test_guard_counts_nested_statements():
    text = "```python\ndef f():\n    x = 1\n    return x\n```"
    _, hit, _ = guard_answer(text, 1, True)
    assert hit  # 3 statements: def + x=1 + return


def test_precheck_blocks_dangerous_imports():
    errs = precheck_code("import os\nprint(os.getcwd())")
    assert any("os" in e for e in errs)
    assert precheck_code("def f():\n    return 1\n") == []
    assert precheck_code("import os", ) != []
    assert precheck_code("while True:\n    pass\n") == []  # loop is a sandbox/timeout concern, not precheck
