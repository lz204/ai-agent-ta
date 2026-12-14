# Python 函数与作用域

## 作用域的 LEGB 规则

名称解析按 `Local → Enclosing → Global → Built-in` 查找。嵌套函数要修改外层变量，使用 `nonlocal`；修改模块级变量使用 `global`。只读取外层变量则不需要声明。

```python
def outer():
    count = 0

    def inner():
        nonlocal count
        count += 1
        return count

    return inner
```

`nonlocal` 只能用于已经绑定的外层局部变量，不能"凭空声明"；`global` 指向模块命名空间。

## 闭包

闭包是"函数 + 定义时的词法环境"。内层函数引用了外层局部变量，且外层函数返回后这些变量仍然存活。

```python
def make_multiplier(n):
    def multiply(x):
        return x * n
    return multiply

times3 = make_multiplier(3)
assert times3(5) == 15
```

闭包与类相比更轻量，但内部状态对外不可见、不可序列化。需要保存状态或调试时，用类或显式参数更清晰。

### 循环变量捕获

闭包捕获的是**变量**而非**值**。在循环中创建多个闭包时，若它们引用同一个循环变量，最终都看到最后一次的值。

```python
funcs = [lambda: i for i in range(3)]
print([f() for f in funcs])  # [2, 2, 2]

funcs = [lambda i=i: i for i in range(3)]
print([f() for f in funcs])  # [0, 1, 2]
```

默认参数在定义时求值，所以 `i=i` 把当前值绑定到该 lambda。另一种写法是 `functools.partial` 或工厂函数。

## 装饰器

装饰器本身是接受函数、返回函数（或可调用对象）的高阶函数。`@decorator` 等价于 `func = decorator(func)`。

```python
import functools
import time

def timed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        print(f"{fn.__name__} took {time.perf_counter() - t0:.3f}s")
        return result
    return wrapper

@timed
def slow_add(a, b):
    time.sleep(0.1)
    return a + b
```

要点：

- `functools.wraps` 保留原函数 `__name__`、`__doc__`、`__wrapped__`，避免调试和框架反射失效。
- 带参数的装饰器是"三层函数"：装饰器工厂返回真正的装饰器。
- 装饰器在**定义时**执行一次，不是每次调用都执行外层代码。
- 异步函数要用 `async def` 包装器并 `await fn(...)`，否则会返回协程而未执行。

### 为什么需要装饰器

日志、计时、鉴权、缓存、重试这些"横切关注点"如果写进每个函数会重复；装饰器把它们从业务逻辑里抽出来，同时保留原函数签名（配合 `wraps`）。但装饰器会改变调用栈和函数对象身份，调试、序列化、类型检查时要留意。
