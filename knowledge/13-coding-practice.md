# 编码与数据练习

## 列表与字典常见操作

`list` 的索引与切片是 O(1) 和 O(k)，`append` 均摊 O(1)，`insert(0, x)` 是 O(n)。`dict` 的查找/插入平均 O(1)，Python 3.7+ 保证插入顺序；遍历时不能修改大小，否则 `RuntimeError`。

```python
from collections import Counter, defaultdict

words = ["a", "b", "a", "c"]
counts = Counter(words)                    # Counter({'a': 2, 'b': 1, 'c': 1})
groups = defaultdict(list)
for w in words:
    groups[w[0]].append(w)
```

## 排序与自定义 key

用 `sorted(items, key=lambda x: (x.priority, x.name))` 做多级排序；`reverse=True` 对全部键反向，若要"优先级升序、名称降序"应分别取负或分两次稳定排序。`functools.cmp_to_key` 只在需要自定义比较逻辑时用，性能不如 key 函数。

```python
from functools import cmp_to_key

def cmp(a, b):
    return (a["score"] < b["score"]) - (a["score"] > b["score"])

rows = sorted(rows, key=cmp_to_key(cmp))
```

## 虚拟环境与依赖管理

每个项目独立 venv，避免全局包冲突。`pip freeze > requirements.txt` 会包含全部传递依赖；更推荐手写直接依赖并使用 `pip install -r requirements.txt`，必要时产生 lock。Python 版本写在 `pyproject.toml` 的 `requires-python`。提交 `.env` 会让密钥泄漏，应只提交 `.env.example`。

## 文件读写与临时文件

`pathlib.Path` 比 `os.path` 更清晰；写文件用 `write_text(text, encoding="utf-8")`。临时目录用 `tempfile.TemporaryDirectory()`，退出 `with` 自动清理。读大文件逐行迭代而不是 `read().splitlines()`。

## 调试与日志

断点之外，最有效的调试是打印"输入、决策点中间状态、输出"的结构化日志，而不是到处 print 字符串。日志级别：DEBUG 细节、INFO 关键流程、WARNING 可恢复异常、ERROR 需要处理的失败。不要把密钥、完整用户隐私写进日志；生产环境避免 f-string 拼接未转义输入。

## 一个典型错误：闭包 + 循环

```python
# 错：所有 lambda 都返回 2
funcs = [lambda: i for i in range(3)]

# 对：把 i 绑定到默认参数
funcs = [lambda i=i: i for i in range(3)]
```

同类错误出现在注册回调、事件处理器与异步任务里；需要的是"在创建时捕获当前值"，而不是在调用时读取变量。

## 另一个典型错误：可变默认参数

`def f(x, bucket=[])` 的 `bucket` 在函数定义时创建一次，多次调用共享。改成 `bucket=None` 并在函数体内 `bucket = [] if bucket is None else bucket`。类似地，dataclass 的可变字段要用 `field(default_factory=list)`。
