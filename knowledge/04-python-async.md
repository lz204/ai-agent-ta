# Python 异步、并发与 GIL

## 三种并行模型

- 多进程（`multiprocessing`）：独立解释器，绕过 GIL，适合 CPU 密集；进程创建和 IPC 有成本。
- 多线程（`threading`）：共享内存，适合 I/O 密集；GIL 让同一时刻只有一个线程执行字节码。
- 协程（`asyncio`）：单线程事件循环，适合高并发 I/O；必须用 `async`/`await`，阻塞调用要放到线程池。

选择顺序：I/O 密集优先 `asyncio`（已有同步库时用 `asyncio.to_thread` 包装）；CPU 密集用多进程或把计算交给原生扩展；只有在简单脚本里才优先考虑多线程。

## 事件循环与协程

协程函数调用后返回协程对象，不会立即执行；必须被事件循环调度或 `await`。`asyncio.run` 创建事件循环、运行顶层协程、最后关闭。

```python
import asyncio

async def fetch(i):
    await asyncio.sleep(0.1)
    return i * 2

async def main():
    results = await asyncio.gather(*(fetch(i) for i in range(3)))
    print(results)

asyncio.run(main())
```

`asyncio.gather` 并发运行多个 awaitable，结果顺序与输入一致；默认只要有一个抛异常就整体失败。需要"一个失败不影响其他"时设 `return_exceptions=True`，再逐个检查结果。

## 阻塞调用的正确处理

在协程里直接调用 `time.sleep`、同步 HTTP、同步文件 IO 会阻塞整个事件循环，表现为所有并发请求一起变慢。用 `asyncio.to_thread` 把阻塞函数丢到线程池：

```python
await asyncio.to_thread(blocking_request, url)
```

CPU 密集计算不应放到 `to_thread`（仍受 GIL 限制），应使用进程池或独立服务。真正的异步 HTTP 客户端（httpx.AsyncClient）比 `to_thread` + requests 更高效。

## 取消、超时与并发限制

`asyncio.wait_for(coro, timeout=3)` 超时后会取消任务，协程需要在 `finally` 里清理；`asyncio.TaskGroup`（3.11+）提供结构化并发，子任务失败时取消兄弟任务并汇总异常。

限制并发用 `asyncio.Semaphore`；不要 create_task 后不保存引用，否则任务可能被垃圾回收。需要后台任务时维护集合并在关闭时 `await`。

## 手动实现失败任务隔离

批量调用外部 API 时，常见模式是 `asyncio.gather(..., return_exceptions=True)`，然后按 `isinstance(result, Exception)` 分类。注意：取消（`CancelledError`）在 Python 3.8+ 继承自 `BaseException` 而不是 `Exception`，不要把它当普通错误吞掉，应重新抛出。

## 常见面试题

**为什么 asyncio 不是多线程？** 事件循环是单线程协作式调度，协程在 `await` 处主动让出；多线程由操作系统抢占式调度。协程没有锁竞争，但一段不 `await` 的代码仍然是原子的（会阻塞其他协程）。

**GIL 是什么？** CPython 解释器中保护对象引用计数的全局锁，使得同一进程内同一时刻只有一个线程执行 Python 字节码。I/O 释放 GIL，因此多线程对 I/O 仍有效；PyTorch 等 C 扩展在计算时也会释放 GIL。
