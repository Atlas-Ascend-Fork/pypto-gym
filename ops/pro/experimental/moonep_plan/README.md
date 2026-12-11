# MoonEP 路由规划（PyPTO Pro）

`LatestDistributedPlan` 根据每张卡的专家需求与本卡的 top-k 选择，计算负载分配和每条路由的虚拟专家编号。多卡路径在一次设备 kernel 启动中完成 Window 需求交换和规划，交换的是专家计数。单卡直接使用本地需求。

对来源卡 `r` 和全局专家 `e`，需求为 `tpe_r[e] = Σ_s Σ_k 1{topk_r[s,k] = e}`。交换后每张卡得到 `dem[r,e] = tpe_r[e]`。令 `L = E/R`，目的卡 `d` 的本地槽编号为 `j ∈ [0, 2L)`。路由结果编码为 `vtopk[s,k] = 2L*d + j`。前 `L` 个槽对应本卡原有专家，后 `L` 个槽通过 `experts_to_copy` 指定副本专家。`cu_seqlens[j]` 是本卡第 0 至第 `j` 个槽接收的路由项总数。

## 接入 MoonEP Buffer

调用方须提供可导入的 `moonep_buffer`、`moonep_context` 及其运行时依赖。将本目录的 `op_kernel` 放在调用方模块目录之前加入 `PYTHONPATH`，然后启动新进程。用 `python -c "import moonep_plan; print(moonep_plan.__file__)"` 确认加载的是本目录入口。通信轮次、流同步与延迟校验由 context 管理，需求交换与路由规划由 PyPTO Pro kernel 执行。

```python
from moonep_context import create_moonep_context, finish_op
from moonep_plan import moonep_plan

ctx = create_moonep_context(group=group)
try:
    plan = moonep_plan(ctx, local_tpe, topk)
    dst_n, cu_seqlens, experts_to_copy, src_n, vtopk = plan
    finish_op(ctx)  # 最后一轮也要检查延迟登记的越界和容量错误。
finally:
    ctx.close()
```

公开入口要求两个输入均为 int32。专家编号越界时用 clamp 后的编号运行，把越界标记留给 context 的下一次检查。上下文同时核对 `cu_seqlens[-1] == S*K`。重复专家逐项计数。公开入口没有 strict 参数。全组路由项总数 `R*S*K` 达到 2³¹ 时会切换规划路径；进程组上限仍为 128。所需 UB 超过 192 KiB 时在入口报错；该预算按 `2*R*E*4` 计算。

返回值为具名五元组，`vtopk` 形状为 `[S,K]`。三份可写输出共用本轮新分配的连续 int32 存储，`cu_seqlens`、`experts_to_copy` 和 `vtopk` 的元素偏移依次为 `0`、`2*E/R`、`2*E/R+E`。旧结果可跨轮保留。`dst_n` 与 `src_n` 指向同一个只读零张量，同设备按 `S*K` 复用。PyPTO 的多 AIV 写入按 512 字节分工。两个输出边界均对齐时 kernel 直接写入公开存储，其余规格先写入已分配的工作区，再在同一流上汇总到紧凑布局。

同一 context 的各 rank 按相同顺序调用。调用者切流时，新的流等待上一次记录的 transport event，再在当前流上发射；多卡共享一个随 context 关闭的 Window。发射后记录事件、检查上一次待验证的结果，检查成功才登记本轮状态。下述低层接口的性能数据须与公开入口的测量区分。

## 低层接口 LatestDistributedPlan

各 rank 使用相同的 token 数 `S`、每个 token 选择的专家数 `K` 和全局专家数 `E`。每张卡传入两个位于当前 NPU、连续存放的 int32 张量。

- `topk[S,K]` 保存本卡各 token 的专家编号，取值为 `[0,E)`。默认规划逐个计算路由项；同一行内的重复编号也要逐项计入 `tpe`。可选的 strict 模式额外要求每行专家编号互异。
- `tpe[E]` 是本卡 `topk` 的直方图，总和为 `S*K`。每个 rank 提供自己的这一行。
- 设进程组大小为 `R`。入口接受 `1 ≤ R ≤ 128`、`R ≤ E ≤ 1024`、`E % R == 0`、`S ≥ 1`、`K ≥ 1`。工作区与输出使用 int32，调用方应选择可表示的规模。低层 `validate_inputs=True` 还要求 `K ≤ E` 和 `S*K < 2³¹`。
- 通过上述 Buffer 入口调用时，规格还受 `2*R*E*4 ≤ 192 KiB` 的 UB 预算约束。多卡 Greedy 工作表超过 96 KiB 或 `R*S*K ≥ 2³¹` 时改用 GM 规划。96 KiB 决定工作表放在哪里，192 KiB 决定公开入口能否接受规格。单卡使用无通信入口。入口检查与真机可运行性分别受设备数、可达的 Window 通信组和可用内存约束。H、Hp 和权重 dtype 属于下游算子，不参与 plan。

在每个 rank 上先设置本地 NPU 并初始化 HCCL 进程组。将本目录的 `op_kernel` 加入 Python 导入路径，再按相同的顺序创建、调用和关闭实例。

```python
from moonep_plan_distributed import LatestDistributedPlan

plan = LatestDistributedPlan(group, experts=E, tokens=S, topk=K)
try:
    zeros, cu, etc, zeros_alias, vtopk, status = plan(tpe, topk)
    # 在创建实例的流上消费结果。下一次调用会复用同一组输出缓冲区。
finally:
    plan.close()
```

`cu[2*E/R]` 为本卡各专家槽的累计结束位置，`etc[R,E/R]` 记录各卡副本槽对应的专家，空槽为 −1。`vtopk[S*K]` 对应按行展开的输入路由。`zeros` 和 `zeros_alias` 指向同一个只读零缓冲区。第六个返回值 `status[1]` 为设备状态，0 表示成功。默认模式要求输入满足上述契约；需要设备检查时，构造实例时传入 `validate_inputs=True`。

## 验证

在仓库根目录运行 A5（Ascend 950）四卡回归。该 pytest 用例在同一 Window 上执行两轮，每轮按 rank 生成不同的需求，用 CPU PyTorch 逐元素检查五项输出与设备状态。

```bash
python -m pytest tests/ops/pro/experimental/moonep_plan -v --mode jit --cards-per-case 4
```

以下命令从算子目录执行。CPU 测试使用 Python 标准库，将整数规划与独立的 CPU 参考结果对照。CPU 回归同时检查专家配额、副本顺序和来源 rank 前缀。编译与真机测试需要支持目标 3510 和 Pro Window 的 CANN、PyPTO Pro、PyTorch 与 torch_npu 环境。共享设备上的真机命令应在调度器分配的资源内运行。

若将注册内存版 PyPTO `3423d7e` 与环境 0 的 weekly CANN（安装目录 `weekly-20261125`）组合使用，毕昇可能在 CANN 自带的 Jetty 头文件报 `-Werror,-Wdeprecated-declarations`。环境 0 的配对验证在两套 SDK 的编译配置中均保留 `-Werror`，并追加 `-Wno-error=deprecated-declarations`，使弃用提示按警告处理。

```bash
python -m unittest discover -s tests -p 'test_*.py'
python tests/check_plan_compile.py --ranks 4 --experts 16 --tokens 1024 --topk 4 --trusted
# 回归多卡 GM 规划分支；生成目标二进制无需 16 张物理卡。
python tests/check_plan_compile.py --ranks 16 --experts 1024 --tokens 17 --topk 3 --trusted
python tests/check_plan_on_npu.py --ranks 4 --experts 16 --tokens 1024 --topk 4 --workers 32 --trusted
python tests/check_plan_on_npu.py --ranks 4 --experts 8 --tokens 65 --topk 2 --workers 4
```

[五项输出对照](tests/compare_standalone_check.py)：将提供 `moonep_golden` 的目录加入 `PYTHONPATH`。以相同的 torchrun 配置、输入规格和输出目录，先用 `--impl reference` 保存参考张量，再用 `--impl pro` 检查 PyPTO Pro 输出和 CPU golden。两次均以 `--context-src` 指定提供 MoonEP 接口和参考入口的模块目录。

[Buffer 契约回归](tests/check_buffer_contract.py) 使用相同的两次 torchrun 调用和参数 `--context-src <模块目录> --out <输出目录>`，覆盖切流、规格变更、输出生命周期及延迟校验。

详细说明见[设备编排与窗口设计](DESIGN.md)和[功能与性能实测](RESULTS.md)。
