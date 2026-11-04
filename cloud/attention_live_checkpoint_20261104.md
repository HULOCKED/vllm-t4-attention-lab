# 2026-11-04 当前接续点

**最新状态：核心实验已推送个人仓库。** 用户完成Git Credential Manager登录后，确认上传；`3f30828b712837c41393eb4a85bfb3bf48a241c5`已推送到 `HULOCKED/vllm-t4-attention-lab` 的main，并用ls-remote核验一致。下文等待仓库创建/认证/推送的文字均为操作历史，不再是阻塞。本轮接续只整理首页、历史索引及核心代码导读，不增加GPU实验，也不修改冻结实验脚本或归档。新增文档尚待本地评审与后续同步；没有上游PR。

用户要求持续自主推进，除 GPU 额度耗尽或真实需要用户参与外不要停下等“继续”。不要把一个子实验 PASS 当作整项工作结束。

当前 Colab T4 已恢复。内置浏览器 id2、tab1；只用网页 DOM，不操作桌面。

## 已完成并保存本地

- 单元格133：固定上游 wheel 恢复和独立 CUDA13.0 编译通过。环境包已下载至 `results/artifacts/attention_cuda_resume_20261104/environment.zip`，SHA256 `49f8dc7bd86319a435fae9c52c9901911c4c95270b3f73b9d2b4ae94fabbf888`。
- 134：SDK 编译通过，但 FA2 链接找不到 `-lcudart`。诊断已下载为同目录 `attempt2_linker_layout.zip`，SHA256 `049bf7dc1e25ad4ad1c24035e0e1a7754c453cce243d80ce4923a22ef2348df5`。
- 135：只在独立 SDK 内增加 `lib64/libcudart.so` 到实际 `lib/libcudart.so.13` 的别名，链接探针和 CUDA 对照 PASS。原始包 `results/artifacts/attention_flashinfer_probe_20261104/evidence.zip`，59421 bytes，SHA256 `3bf264f2018bfb1dae9c5262352c83ea8bc6eaa8f16027f0d4f3844d3821b36d`，离线审计42个样本通过。
- 136：28 输入、84 版本检查、588 GPU 样本 PASS。`results/artifacts/attention_flashinfer_boundaries_20261104/evidence.zip`，80166 bytes，SHA256 `fc2fa572e41981f45cab722de1dacd0ec4195830619205400efd24118805c6a1`，离线审计通过。报告 `results/t4_attention_flashinfer_20261104_summary.md`。

## 引擎实验已完成；最新接续见末尾

创建137后浏览器全页 DOM 获取出现长超时，之后恢复浏览器访问并重连。重连分配了新运行时。137运行时发现环境不存在，尚未修改后端文件。

**138 正在执行完整恢复与原生引擎 A/B/A 单元格**：`cloud/resume_cuda_engine_20261104_colab.py`，本地生成的 bundle 为 `cloud/attention_cuda_engine_bundle.zip`，SHA256 `9d4a6039c150503cb8da7299b8de7f41ce5fb64165b929de8d65066dacc5454a`。

已见 `EXACT_UPSTREAM_ENV_READY`、`CUDA130_TOOLCHAIN_READY`、`CUDA130_LINK_READY`，当前进入 `ENGINE_PHASE_START A1_triton`，日志确认 `AttentionBackendEnum.TRITON_ATTN`。**此时还没有引擎完整结果，不能宣称 PASS 或服务收益。**

138 的 DOM id 是 `cell-Kjn-kflhaQn2`。优先读取其 iframe 的 `body.innerText()` 并截取末尾，不要反复获取整份巨型笔记本 domSnapshot（可能长超时）。`tab.playwright.frameLocator('#cell-Kjn-kflhaQn2 iframe').locator('body').innerText(...)` 已成功读取实时输出。

本次第二个新环境安装报告链接在138输出中，运行时原包名 `upstream_install_20261104_023615_utc.zip`，7132 bytes，SHA256 `b66b80678671fa267be027be17b6ef52d492963397e82bebb715a9acabbd1e0a`，**尚未下载**。应一并保存，但不要覆盖133的环境包。

## 引擎实验范围和下一步

驱动 `benchmarks/bench_attention_cuda_engine.py`：固定 Qwen2.5-0.5B revision、FP16、14/2/64，原生 `LLM.generate` 串行单输出token墙钟耗时，**不是 HTTP、不是流式 TTFT**。三种内容×四长度，每个组合4轮，48正式样本/阶段；两轮预热和16-token decode smoke。A1/A2为原版TRITON_ATTN，B为FLASHINFER。所有阶段 sampler环境开关统一为0。

仅在B子进程运行期间临时把固定 `flashinfer.py` 的 SM80 admission floor 调为SM75，借鉴已有上游PR#55380方向。原文件SHA256 `bd5dd636e7979b81160c263f6a659cad6d7995f11429bcc41b310da8a6af80f5`。这不是新的重复恢复PR，也不能把这个实验专用许可推广为所有SM75模型支持。驱动会在失败或正常结束时还原该文件，SIGTERM已注册还原处理。

后续应继续观察138。完成后立即下载 `Download verified cuda_engine ZIP`，核验归档，离线重算48×3样本、token/logprob、后端选择与源码还原。若失败，先保存完整日志，按实际根因修复。尚无该新实验的离线审计器，需在得到实际结构后补充。继续工作，直到GPU额度再次明确耗尽或真正需要用户参与。

## 最新状态

138 已完成，原始 `evidence.zip` 已下载到 `results/artifacts/attention_cuda_engine_20261104/`，106731 bytes，SHA256 `95cc621aff713f58f7ac8a3ca3779fe2b91f667bee5bef4e37bb1ad595d78e76`。`scripts/analyze_attention_cuda_engine.py` 离线审计通过，144正式请求、输出token一致，logprob最大差0.002444（阈值0.01）。512/964/2001原生引擎耗时下降34.3%/58.9%/75.0%；q128基线漂移14.1%超出10%界限，审计明确 `baseline_drift_within_10_percent=false`，不能声称全部性能质量检查通过。不要拿这些数值当HTTP或吞吐量收益。

第二个安装报告已经保存为 `results/artifacts/attention_cuda_resume_20261104/engine_environment.zip`，SHA256为上述b66b...。139/140只读检查已再次确认FlashInfer后端源码SHA精确还原bd5dd...；139子进程输出没有显式捕获，140增加capture_output后可见。

141 的实际CUDA调用和参考校验成功，但cuobjdump不支持 `--demangle`，已保存失败包 `attention_cuda_codegen_20261104/attempt1_disassembly.zip`，SHA256 `c7628b3d5bcdaf76970fe3a743c40503db8e3589914d562cf6732ef266290c39`。142改为cuobjdump后接c++filt成功，本地冻结驱动为 `benchmarks/bench_attention_cuda_codegen.py`，成功bundle SHA256 `c4fc60b3813d694e8f72d729544f1fdc3ba5ad14e22cba383a95f105dbaf6651`。143仅做CPU导出，已完成。

**SASS完整包已经取回本地并离线审计通过**：`results/artifacts/attention_cuda_codegen_20261104/evidence.zip`，9417285 bytes，SHA256 `85098a8b5e2ff1e5e693ebfa436fdb5dbf8df0f4db16297cee35a6e0b02b57db`。9成员、104函数，唯一实际GPU符号精确匹配SM75函数，其中272条静态HMMA。完整.so、原始/解码SASS、trace、脚本都在包中；不等于动态指令计数或硬件利用率。源码保持不变。不要重跑已完成GPU实验。

**浏览器读取超时根因已找到**：Colab单元格在shadow DOM中，全局CSS `#cell-... iframe`会匹配0。角色穿透定位成功：`tab.playwright.frameLocator('role=region[name="单元格 143：代码单元格："] >> iframe').locator('body').innerText()`。142同方式定位 `a[download]` 读取href后解码，成功保存整个9.4MB ZIP。不要再用全局id选择器或巨型全页domSnapshot反复尝试。

最新本地入口 `scripts/verify_project_evidence.py` 已实际运行：HTTP、Triton算子、PTX、CUDA算子、原生引擎、SASS六条主线全部离线复核，最终 `EVIDENCE_VERIFIED_WITH_PERFORMANCE_LIMITATION` 保留q128漂移。导读 `docs/project_guide.md`，讨论草稿已更新Nov4结果但未发送。`scripts/prepare_local_review.py`用于本地审阅快照，不commit、不上传。

用户提供目标 `https://github.com/HULOCKED/vllm-t4-attention-lab` 后，首次只读访问因无凭据失败；随后用户完成登录，空仓库核验及推送预演成功，并明确确认上传。核心提交3f30828已经推送main且核验一致。当前无需重跑GPU实验；接续为本地文档整理、代码学习和人工审阅，新增文档的同步尚未执行。不要把早期认证失败重新当成当前阻塞。

工具路径已确认：`/content/vllm_upstream_be09292/.venv/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump` 及 `nvdisasm`；PATH还有 `/usr/local/cuda/bin` 对应工具。已编译模块位于 `/root/.cache/flashinfer/0.7.2.post1/75/cached_ops/batch_prefill_with_kv_cache_dtype_q_f16_dtype_kv_f16_dtype_o_f16_dtype_idx_i32_head_dim_qk_64_head_dim_vo_64_posenc_0_use_swa_False_use_logits_cap_False_f16qk_False_kv_stride_equal/`。
