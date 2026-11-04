# 核心代码导读：到底优化了什么

先抓住主线：本项目的实际改动是**满足保护条件时，把已有Triton Attention的启动配置从4个warp调为2个**。分页寻址、因果遮罩和Attention算法沿用固定上游实现。价值在于找到真实热点、做出可测的改动，并排除错误计时和过度归因。

## 1. 先认识四组文件

| 阅读顺序 | 文件 / 入口 | 要回答的问题 |
|---|---|---|
| 1 | [实际上游补丁](../patches/vllm_be09292f0_sm75_attention_warps2.patch) | 改了哪几行，哪些输入可以命中？ |
| 2 | [fixture / validate / capture](../benchmarks/bench_attention_warps.py) | 输入和参考答案如何独立构造？ |
| 3 | [固定wheel算子驱动](../benchmarks/bench_attention_upstream_kernel.py)、[measure](../benchmarks/bench_attention_boundaries.py) | 如何计时、核对真正启动的配置？ |
| 4 | [上游HTTP驱动](../benchmarks/bench_attention_upstream_e2e.py)、[run_phase](../benchmarks/bench_attention_e2e_clean.py) | 算子怎样接入真实服务并验证收益？ |

`bench_attention_warps.py`起源于0.32.0实验，它的`main()`固定旧版本。后续驱动复用其中的输入/校验辅助函数，使用自己的版本和源码检查。不要在新的固定上游环境里直接运行这个旧`main()`来替代后续实验。

## 2. Attention算什么：先看数学，再看缓存

单个query head的计算是：

```text
scores = Q @ K.T / sqrt(head_dim)
scores[看不到的位置] = -inf
output = softmax(scores) @ V
```

Prefill一次处理一段新的query token；Decode通常每条序列新增一个token，但仍要读取之前的K/V。这里的优化主线是长Prefill；已有KV前缀的合成算子也做过验证，但不能据此声称覆盖完整chunked-prefill调度。

模型有14个Q head、2个KV head、每头64维，属于 **GQA（Grouped-Query Attention，分组查询注意力）**：每7个Q head共享一组K/V。模型hidden size为14×64=896。

```mermaid
flowchart LR
    A[Q heads 0至6] --> C[KV head 0]
    B[Q heads 7至13] --> D[KV head 1]
    C --> E[分别计算各Q head的输出]
    D --> E
```

共享K/V不意味着这7个Q head的输出相同。`fixture()`的FP32参考用`repeat_interleave(HQ // HK)`显式展开K/V，便于独立计算；实际分页kernel按head索引共享读取，并不需要这样复制缓存。

## 3. 分页KV：逻辑token怎样找到物理地址

相关输入的逻辑形状：

```text
q, out       [所有序列本轮query总数, 14, 64]
k, v         [物理页数, page_size, 2, 64]
block_table  [序列数, 每序列页表容量]
cu_seqlens_q [序列数+1]，每条序列query的累积起点
seqused_k    [序列数]，每条序列有效KV长度（前缀+本轮query）
```

页表像一本目录：逻辑页顺序连续，物理页可以分散。以page size=16、某序列页表`[9, 2, 7]`为例，逻辑token位置19位于逻辑页1、页内槽位3，因此读物理页2的槽位3。

```mermaid
flowchart LR
    A[逻辑位置19] --> B[19整除16等于1]
    A --> C[19模16等于3]
    B --> D[block_table中的第1项是2]
    C --> E[物理页2的槽位3]
    D --> E
```

不能只用连续偏移`k[19]`替代页表寻址。测试中随机打乱物理页，正是为了让这种错误无法碰巧通过。

**Shape是逻辑尺寸，stride是实际跨步。** `fixture()`从较大的Q存储中取切片，并从packed K/V构造带stride的视图；形状正确不代表连续存储。参考计算使用逻辑K/V；被测实现读取带stride的分页K/V。它验证了这些具体布局，不等于验证任意stride。

## 4. 前缀与因果mask：最容易错一个位置

设本轮有Q个query，已经有P个前缀token，KV总长为P+Q。本轮第j个query的绝对位置是P+j，只能看到满足`key_position <= P+j`的位置。

例如Q=3、P=5，KV位置为0～7：

| 本轮query j | 绝对位置 | 可见KV位置 |
|---:|---:|---|
| 0 | 5 | 0～5 |
| 1 | 6 | 0～6 |
| 2 | 7 | 0～7 |

只写`key_position <= j`会错误屏蔽已有前缀。`fixture()`明确用`prefix + arange(qlen)`构造独立mask；后续非零前缀输入会检查这条路径。

## 5. Triton逻辑块和CUDA线程块不是同一个概念

在[冻结上游源码](../results/artifacts/upstream_review_20261102/vllm__v1__attention__ops__triton_unified_attention.py)中，阅读顺序是`unified_attention()`选择参数 → `kernel_unified_attention[grid]`启动 → kernel内部加载Q/K/V、按tile循环、更新softmax、写回。

| 名称 | 含义 |
|---|---|
| `BLOCK_M` | 当前计算块的逻辑行数，行中组合了query位置和组内head |
| `BLOCK_Q` | query块起点的token步长 |
| `TILE_SIZE` | 每轮处理的KV位置数量 |
| `num_warps` | 一个program/线程块使用多少个warp |

**`BLOCK_M`不是线程数，也不是纯token数。** 对本模型，`num_queries_per_kv=7`，原版取`BLOCK_M=16`、`BLOCK_Q=16//7=2`。行索引按源码计算：

```python
query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
query_head = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
```

例如query块0、KV head0、逻辑行8对应本轮query1、Q head1。实际加载和写回还依赖边界mask及stride；不能把16行直接解释成16个token，也不能把多出的逻辑行自行认定为无效padding。本项目没有重写这些映射。

kernel使用分块的online softmax：逐块更新最大值M、归一化和L与输出累加器acc，最后输出`acc/L`。大白话是边读一块K/V边更新结果，不必把完整attention score矩阵写回显存。这是沿用上游算法，本轮没有改写。

## 6. 策略保护到底保护什么

[实际上游补丁](../patches/vllm_be09292f0_sm75_attention_warps2.patch)插在`launch_num_warps`、`launch_num_stages`初始化之后，只有条件命中才设置`launch_num_warps=2`。末尾launch代码把它传给Triton；不命中时沿用上游选择。

| 条件组 | 作用 |
|---|---|
| SM75、CUDA、FP16 | 限定本轮研究的架构与精度 |
| 14/2/64、单序列、query128～2001、page16/32 | 限定研究对象与边界 |
| 普通causal、无滑窗/额外bias/sinks等 | 避免把其他attention语义也纳入结论 |
| 不启用量化、TD及其他特殊路径 | 保留未建立证据的原路径 |

保护条件表达的是**拟限制的适用范围**，不是“所有满足它的运行场景都穷举验证过”。尤其是prefix长度没有被guard固定；已有11个命中的合成前缀输入，不能证明任意前缀、split-K或真实chunked-prefill都已覆盖。q128虽在guard内，HTTP仍没有稳定收益，这也是最终集成评审要处理的地方。

`kernels/attention_sm75_policy.py`是旧wheel的补丁生成器，固定旧源码SHA；不要直接拿它修改任意vLLM版本。最终上游补丁对应另一份固定源码，其原版/候选SHA和实际执行版本见[官方wheel报告](../results/t4_attention_upstream_e2e_20261103_summary.md)。

## 7. 为什么线程少了反而可能快

一个warp有32个线程，4→2 warps意味着每块128→64线程。逻辑任务没有减半，编译器重新分配每个线程的工作和寄存器。

本次q964服务trace记录：

| 资源观察 | 原版4-warps | 候选2-warps |
|---|---:|---:|
| registers/thread | 210 | 236 |
| 分配的registers/block | 27648 | 15360 |
| 静态可驻留blocks/SM | 2 | 4 |
| 估计warp occupancy | 25% | 25% |

单线程寄存器增加，但每块总分配下降，静态资源模型允许放下更多块。驻留warp估计仍为`2×4 = 4×2 = 8`，所以不能说occupancy翻倍。分配还受硬件粒度取整影响，不能只用`registers/thread × threads`替代分配量。

这提供了机制假设；尚无硬件计数器证明实际并发块、stall或带宽怎样变化。速度结论来自计时，资源模型帮助解释，二者不能互相代替。

## 8. 正确性、算子和服务分别怎样验证

**正确性：** `validate()`每次先把输出填NaN，运行后检查有限值，再与独立FP32参考比较，重复3次。判据为：

```text
scaled_error = max(abs(output-reference) / (0.002 + 0.01*abs(reference)))
scaled_error <= 1 才通过
```

填NaN能发现未写回的位置；FP32参考仍以实际FP16输入为起点，不是原始无限精度输入。服务另外核对token ID及选中token logprob，并做16-token decode smoke；不是全词表logits对齐。

**单算子：** 预热后，每版本CUDA Graph包含8次调用；每次计时重放2次，CUDA Event测得毫秒数乘1000后除以16，得到每次调用微秒。7轮中随机交错版本顺序，记录所有样本。编译、planning和Python单次启动开销不在图重放计时中，不能把该数值当完整服务耗时。

**服务：** A1原版 → B候选 → A2还原。每阶段采用同一组固定token ID及顺序，先预热和短profile核对真实启动，停止profiler后再次预热，才做48次正式请求。对照耗时采用`(median(A1)+median(A2))/2`，延迟下降为`1-B/对照`。

```mermaid
sequenceDiagram
    participant T as 实验驱动
    participant S as vLLM服务
    T->>S: 启动A1并预热、核对launch
    T->>S: profiler停止后再次预热并计时
    T->>S: 启动B并重复同一负载
    T->>S: 还原A2并重复同一负载
    T->>T: 对齐输出，重算中位数和漂移
```

A/B/A能暴露时间漂移，不能证明没有所有干扰或取得统计显著性。q128异常保留；关闭阶段的错误也保留在报告中。恢复源码是异常处理的一部分，不代表服务长期稳定性已经建立。

## 9. 更深一层：为什么还做CUDA对照

实际PTX表明，本轮SM75原版/候选都走FMA，没有MMA。FlashInfer FA2的实际启动符号与含272条静态HMMA的SM75 SASS函数精确对应。这解释了为什么在现有Triton路径上调warp之后仍有较大后端差距。

但静态指令出现次数不是运行次数，Tensor Core存在也不等于利用率已测出。CUDA实现还改变了分块与算法调度，因此不能把约28.6×的算子比值全部归因于HMMA，或把它当作自己的kernel实现成果。CUDA原生引擎结果也不能替换自己的Triton HTTP优化结果。

## 10. 现在可以自己做的阅读练习

本轮只需CPU和代码阅读，不用重开Colab：

1. 打开补丁，找出唯一改变launch配置的赋值；解释三个会回退的输入。
2. 用page16、页表`[9,2,7]`算出逻辑位置19的物理页/槽位；再解释prefix5的第一行mask。
3. 从`capture()`与`measure()`找出为什么计时除以16；比较算子计时与HTTP计时包含的开销。
4. 用资源表解释为什么寄存器/线程增加，却不能说occupancy翻倍。
5. 执行 `python scripts/verify_project_evidence.py`，确认q128限制仍在，再尝试用自己的话讲清28.7%与75.0%分别来自什么实验。

能独立回答这些问题，才适合继续评审上游集成或在面试里展开讲解；阅读导读本身不代表已经完成了人工代码审阅。
