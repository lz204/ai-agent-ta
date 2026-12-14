# Python 基础

## 可变对象与不可变对象

Python 中一切皆对象，变量是对象的引用。区分"可变/不可变"看的是对象本身能否原地修改，而不是赋值语句。

- 不可变：`int`、`float`、`str`、`bytes`、`tuple`、`frozenset`。对不可变对象执行 `+=` 会创建新对象。
- 可变：`list`、`dict`、`set`、`bytearray`。原地修改不会改变 `id()`。

默认参数是可变对象是经典坑：函数定义时只求值一次。

```python
def append_bad(item, bucket=[]):
    bucket.append(item)
    return bucket

append_bad(1)  # [1]
append_bad(2)  # [1, 2] —— 不是每次新建
```

正确写法是把默认值设为 `None`，在函数体内再创建容器。

## 浅拷贝与深拷贝

`copy.copy` 只复制最外层容器；嵌套列表仍然共享。`copy.deepcopy` 递归复制，但会额外处理循环引用和自定义 `__deepcopy__`。

```python
import copy
a = [[1], [2]]
b = copy.copy(a)
b[0].append(9)
print(a)          # [[1, 9], [2]]

c = copy.deepcopy(a)
c[0].append(7)
print(a)          # [[1, 9], [2]]
```

面试里常见的追问是"不可变对象为什么能当 `dict` 的键"：键的哈希值在整个生命周期内必须稳定；若键是可变的，修改后哈希变化会导致查不到。

## 字符串与编码

Python 3 的 `str` 是 Unicode 码点序列，`bytes` 是字节序列。两者通过 `.encode()` / `.decode()` 转换，必须显式指定编码，推荐 `utf-8`。

```python
text = "中文"
raw = text.encode("utf-8")     # b'\xe4\xb8\xad\xe6\x96\x87'
assert raw.decode("utf-8") == text
```

在 Windows 上用 `open()` 不写 `encoding="utf-8"` 可能按系统代码页（cp936）读写，导致乱码或 `UnicodeDecodeError`。工程代码应显式编码，或统一配置 `PYTHONUTF8=1`。

## 列表推导式与生成器表达式

列表推导式在内存中一次生成完整列表；生成器表达式惰性求值，内存占用与数据量无关，但只能遍历一次。

```python
squares = [x * x for x in range(10**6)]      # 约 8MB 指针 + int 对象
lazy = (x * x for x in range(10**6))         # 几乎不占内存
```

判分或大数据处理场景，优先用生成器把"过滤 + 转换"串起来；但如果需要多次遍历或随机索引，就要落成列表。
