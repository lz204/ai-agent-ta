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


def test_guard_handles_crlf_tilde_and_spaced_fences():
    body = "for i in range(3):\n    print(i)\n    total += i"
    variants = {
        "crlf": "思路：\r\n```python\r\n" + body.replace("\n", "\r\n") + "\r\n```\r\n",
        "tilde": "思路：\n~~~python\n" + body + "\n~~~\n",
        "spaced": "思路：\n  ``` python  \n" + body + "\n  ```  \n",
        "four": "思路：\n````\n" + body + "\n````\n",
    }
    for name, text in variants.items():
        assert has_runnable_code(text), name
        new, hit, _ = guard_answer(text, 1, True)
        assert hit, name
        assert "print(i)" not in new, name


def test_guard_strips_all_fence_variants_and_keeps_prose():
    text = "说明\n~~~python\nfor i in range(3):\n    print(i)\n    total += i\n~~~\n结束"
    out, hit, _ = guard_answer(text, 1, True)
    assert hit and "print(i)" not in out and "（代码已省略）" in out and "结束" in out


def test_guard_blocks_unterminated_fence():
    text = "思路：\n```python\nfor i in range(3):\n    print(i)\n    total += i\n"
    assert has_runnable_code(text)
    assert guard_answer(text, 1, True)[1] is True


def test_precheck_blocks_dangerous_imports():
    errs = precheck_code("import os\nprint(os.getcwd())")
    assert any("os" in e for e in errs)
    assert precheck_code("def f():\n    return 1\n") == []
    assert precheck_code("import os", ) != []
    assert precheck_code("while True:\n    pass\n") == []  # loop is a sandbox/timeout concern, not precheck
