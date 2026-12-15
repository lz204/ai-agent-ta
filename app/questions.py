"""Curated question bank with trusted test cases.

Test-case ``input`` expressions are evaluated inside the grading container with
the student's namespace; ``expected`` is ``str(result)``.  Keep inputs simple
(literals + the function under test) so the expected representation is stable.
"""
from __future__ import annotations

QUESTIONS: list[dict] = [
    {
        "quiz_id": "q_001",
        "title": "两数之和",
        "topic": "列表与哈希表",
        "difficulty": 1,
        "prompt": "实现 two_sum(nums, target)：给定整数列表 nums 和整数 target，返回和等于 target 的两个元素下标（列表形式）。假设恰好有一组答案，不能重复使用同一元素。",
        "starter": "def two_sum(nums, target):\n    ...\n",
        "test_cases": [
            {"input": "two_sum([2, 7, 11, 15], 9)", "expected": "[0, 1]"},
            {"input": "two_sum([3, 2, 4], 6)", "expected": "[1, 2]"},
            {"input": "two_sum([3, 3], 6)", "expected": "[0, 1]"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_002",
        "title": "有效的括号",
        "topic": "栈与字符串",
        "difficulty": 1,
        "prompt": "实现 is_valid(s)：给定只包含 '(', ')', '{', '}', '[', ']' 的字符串，判断括号是否有效匹配，返回 bool。",
        "starter": "def is_valid(s):\n    ...\n",
        "test_cases": [
            {"input": "is_valid('()[]{}')", "expected": "True"},
            {"input": "is_valid('(]')", "expected": "False"},
            {"input": "is_valid('([{}])')", "expected": "True"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_003",
        "title": "二分查找",
        "topic": "数组与二分",
        "difficulty": 1,
        "prompt": "实现 binary_search(nums, target)：nums 是升序列表，返回 target 的下标；不存在返回 -1。要求 O(log n)。",
        "starter": "def binary_search(nums, target):\n    ...\n",
        "test_cases": [
            {"input": "binary_search([1, 3, 5, 9], 5)", "expected": "2"},
            {"input": "binary_search([1, 3, 5, 9], 7)", "expected": "-1"},
            {"input": "binary_search([], 1)", "expected": "-1"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_004",
        "title": "带缓存的斐波那契",
        "topic": "递归与记忆化",
        "difficulty": 2,
        "prompt": "实现 fib(n)：返回第 n 个斐波那契数（fib(0)=0, fib(1)=1）。n 可能到 50，朴素递归会超时，请用记忆化或迭代。",
        "starter": "def fib(n):\n    ...\n",
        "test_cases": [
            {"input": "fib(10)", "expected": "55"},
            {"input": "fib(0)", "expected": "0"},
            {"input": "fib(50)", "expected": "12586269025"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_005",
        "title": "快速排序",
        "topic": "分治与递归",
        "difficulty": 2,
        "prompt": "实现 quick_sort(nums)：返回按升序排好的新列表，不要修改原列表。",
        "starter": "def quick_sort(nums):\n    ...\n",
        "test_cases": [
            {"input": "quick_sort([3, 1, 2])", "expected": "[1, 2, 3]"},
            {"input": "quick_sort([])", "expected": "[]"},
            {"input": "quick_sort([5, 5, 1])", "expected": "[1, 5, 5]"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": True,
    },
    {
        "quiz_id": "q_006",
        "title": "闭包计数器",
        "topic": "闭包与高阶函数",
        "difficulty": 2,
        "prompt": "实现 make_counter()：返回一个函数，每次调用它时让计数加一并返回当前计数值（第一次调用返回 1）。",
        "starter": "def make_counter():\n    ...\n",
        "test_cases": [
            {"input": "(lambda c: (c(), c()))(make_counter())", "expected": "(1, 2)"},
            {"input": "make_counter()()", "expected": "1"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_007",
        "title": "词频统计",
        "topic": "字典与字符串",
        "difficulty": 1,
        "prompt": "实现 word_count(text)：text 是用空格分隔的单词，返回单词到出现次数的字典。",
        "starter": "def word_count(text):\n    ...\n",
        "test_cases": [
            {"input": "word_count('a b a')", "expected": "{'a': 2, 'b': 1}"},
            {"input": "word_count('')", "expected": "{}"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_008",
        "title": "合并区间",
        "topic": "排序与区间",
        "difficulty": 2,
        "prompt": "实现 merge_intervals(intervals)：输入是若干 [start, end] 区间，合并所有重叠区间，返回按 start 升序的列表。",
        "starter": "def merge_intervals(intervals):\n    ...\n",
        "test_cases": [
            {"input": "merge_intervals([[1, 3], [2, 6], [8, 10]])", "expected": "[[1, 6], [8, 10]]"},
            {"input": "merge_intervals([])", "expected": "[]"},
            {"input": "merge_intervals([[1, 4], [4, 5]])", "expected": "[[1, 5]]"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
    {
        "quiz_id": "q_009",
        "title": "函数组合",
        "topic": "闭包与高阶函数",
        "difficulty": 2,
        "prompt": "实现 compose(f, g)：返回一个新函数 h(x) = f(g(x))。",
        "starter": "def compose(f, g):\n    ...\n",
        "test_cases": [
            {"input": "compose(lambda x: x + 1, lambda x: x * 2)(3)", "expected": "7"},
            {"input": "compose(lambda x: x * 2, lambda x: x + 1)(3)", "expected": "8"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": True,
    },
    {
        "quiz_id": "q_010",
        "title": "扁平化嵌套列表",
        "topic": "递归与生成器",
        "difficulty": 2,
        "prompt": "实现 flatten(nested)：把任意深度的嵌套列表（元素为整数或列表）扁平化成一个列表。",
        "starter": "def flatten(nested):\n    ...\n",
        "test_cases": [
            {"input": "flatten([1, [2, [3]], 4])", "expected": "[1, 2, 3, 4]"},
            {"input": "flatten([])", "expected": "[]"},
        ],
        "time_limit_ms": 1000,
        "is_assignment": False,
    },
]

BY_ID = {q["quiz_id"]: q for q in QUESTIONS}

TOPIC_KEYWORDS = {
    "q_001": ["两数之和", "two_sum", "哈希"],
    "q_002": ["括号", "is_valid", "栈"],
    "q_003": ["二分", "binary_search"],
    "q_004": ["斐波那契", "fib", "记忆化"],
    "q_005": ["快排", "快速排序", "quick_sort", "分治"],
    "q_006": ["闭包", "计数器", "make_counter"],
    "q_007": ["词频", "word_count"],
    "q_008": ["合并区间", "merge_intervals", "区间"],
    "q_009": ["compose", "组合", "高阶函数"],
    "q_010": ["扁平", "flatten", "生成器"],
}


def pick_question(user_text: str = "", exclude: set[str] | None = None, user_id: str = "default") -> dict:
    """Pick a question: keyword match first, then lowest attempt history, else q_001."""
    exclude = exclude or set()
    text = (user_text or "").lower()
    for q in QUESTIONS:
        if q["quiz_id"] in exclude:
            continue
        kws = TOPIC_KEYWORDS.get(q["quiz_id"], [])
        if any(k.lower() in text for k in kws):
            return q
    from app.memory.store import db

    with db() as conn:
        rows = conn.execute(
            "SELECT quiz_id, COUNT(*) n FROM attempts WHERE user_id=? GROUP BY quiz_id", (user_id,)
        ).fetchall()
    counts = {r["quiz_id"]: r["n"] for r in rows}
    candidates = [q for q in QUESTIONS if q["quiz_id"] not in exclude] or QUESTIONS
    candidates.sort(key=lambda q: (counts.get(q["quiz_id"], 0), q["quiz_id"]))
    return candidates[0]


def public_quiz(quiz: dict) -> dict:
    return {
        "quiz_id": quiz.get("quiz_id"),
        "title": quiz.get("title"),
        "topic": quiz.get("topic"),
        "difficulty": quiz.get("difficulty"),
        "prompt": quiz.get("prompt"),
        "starter": quiz.get("starter"),
        "is_assignment": bool(quiz.get("is_assignment")),
        "time_limit_ms": quiz.get("time_limit_ms"),
    }
