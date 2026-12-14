# Python 面向对象、异常与迭代协议

## 类、实例与属性查找

实例属性存放在 `__dict__`，找不到时按 MRO（方法解析顺序）去类上找。`@property` 把方法包装成属性访问，常用于校验、惰性计算和兼容旧接口。

```python
class Account:
    def __init__(self, balance=0):
        self._balance = balance

    @property
    def balance(self):
        return self._balance

    @balance.setter
    def balance(self, value):
        if value < 0:
            raise ValueError("negative balance")
        self._balance = value
```

`@classmethod` 的第一个参数是类，常用于替代构造器；`@staticmethod` 只是放在类命名空间里的普通函数。`super()` 遵循 MRO，不是简单地调用父类。

## 数据类与可变性

`@dataclass` 根据字段生成 `__init__`、`__repr__`、`__eq__`。`frozen=True` 生成不可变实例（但若字段本身是 list 仍可变），`slots=True` 减少内存并禁止动态添加属性。

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    tags: tuple = field(default_factory=tuple)
```

## 异常处理

`try/except/else/finally`：`else` 只在没有异常时执行，`finally` 无论是否异常都执行，适合释放资源。裸 `except:` 会吞掉 `KeyboardInterrupt` 和 `SystemExit`，应避免。

```python
try:
    value = int(raw)
except (TypeError, ValueError) as exc:
    raise ValueError(f"bad integer: {raw!r}") from exc
else:
    print("parsed", value)
finally:
    cleanup()
```

自定义异常应继承 `Exception`，并保留原始异常链（`from exc`）。不要用异常控制正常流程；但对于"校验失败"这种预期分支，返回错误对象比抛异常更便于批量处理。

## 迭代器与生成器协议

可迭代对象实现 `__iter__`，返回迭代器；迭代器实现 `__next__`，耗尽时抛 `StopIteration`。生成器函数（含 `yield`）自动实现这两个接口。

```python
def chunks(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]

class Countdown:
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return self

    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        self.n -= 1
        return self.n
```

## 上下文管理器

`with` 语句调用 `__enter__` / `__exit__`。资源释放、临时环境变量、数据库事务都适合用上下文管理器。`contextlib.contextmanager` 可以用生成器快速写一个。

```python
from contextlib import contextmanager

@contextmanager
def transaction(conn):
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
```

注意：`__exit__` 返回真值会吞掉异常；返回 `None`/`False` 才会继续抛出。写库封装时不要无意中吞异常。
