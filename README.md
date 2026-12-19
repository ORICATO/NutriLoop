# NutriLoop · 食品包装营养成分表识别与结构化分析

## M8 · 本机整改与附加验证

在原开发电脑上双击 [M8-启动工作台.cmd](M8-启动工作台.cmd)，进入 [新版工作台](http://127.0.0.1:8861/) 或 [整改验证页](http://127.0.0.1:8861/?tab=revision)。[分时标注](http://127.0.0.1:8864/) 的 24 份任务已经完成，重新进入不会覆盖正式记录。M8 需要原有的本机模型、环境和授权资料，不能覆盖 M7 课程包。

查看[逐项整改与操作说明](docs/M8-逐项整改与操作说明.md)、[数据保管与转交边界](docs/M8-数据保管与转交边界.md)、[匿名汇总](evidence/m8/)及[补充包说明](docs/M8-补充包使用说明.md)。双击 [M8-离线核查.cmd](M8-离线核查.cmd) 可在补充材料齐全时复算保存的指标。新解析沿用 R1-B17 的原始检测与 OCR 输出，独立补拍、额外训练对照和原始 40 款锁定测试分开记账。

## M7 · 课程交付和现场演示

**接收人从这里开始。** 将完整压缩包解压到短路径，例如 `D:\NutriLoop`。不要在压缩软件内直接启动。以下入口属于本阶段交付版。目录中的 M3–M6 入口保留供原开发机追溯。

| 顺序 | 操作 | 实际作用 |
|---|---|---|
| 1 | 双击 [verify.cmd](verify.cmd) | 核对全部文件、版本、配对成绩和时延。只需 Windows Python 3.12 或 WSL 的 Python 3.12 |
| 2 | 双击 [start.cmd](start.cmd) | 默认 GPU 优先，启动 [本机交付工作台](http://127.0.0.1:8841/)。在命令提示符执行 `start.cmd cpu` 可使用已准入的 ONNX W16 |
| 3 | 双击 [replay.cmd](replay.cmd) | 有授权的完整 M6 评估档案时，原生模式重放 M0-s17，CPU 兼容模式重放 M-CPU-w16，独立保存结果 |
| 4 | 双击 [stop.cmd](stop.cmd) | 核实进程身份后停止本版服务。训练或重放中须等待任务结束 |
| 可选 | 停机后运行 [retrain.cmd](retrain.cmd) | 在 NVIDIA GPU 上从官方起点复训 R0-17，核对双模型参数。只取 30 张冷启动训练图，不接入评估档案 |

现场讲解可以先开 [交互式闭环演示图](docs/M7-闭环演示地图.html)，依次切换架构、异常回流与版本契约。查看结果时直接打开 [离线进化账本](evidence/m6/index.html)，两页都无需 WSL。另见[交付及答辩说明](docs/M7-交付与答辩彩排.md)与[第三方来源和许可](THIRD_PARTY.md)。本项目的程序按 [AGPL-3.0](LICENSE) 交付，随附完整项目源码。

**环境要求。** 完整运行面向 Windows + WSL2 Ubuntu-24.04 x86-64，系统 Python 3.12、uv、至少 4 个可用逻辑处理器。首次安装需要已缓存的匹配依赖或能联网访问配置的包源。已包含编译后的网页，无需为启动另装 Node.js。完成安装后，识别、Label Studio、核查及有授权的重放均在本机进行。Ubuntu 内也可从项目根目录运行 `python3.12 -B -m scripts.m7_launch start cpu`。

交付包提供历史权重、字典、训练清单、4 份完整训练快照及其余版本允许转交的材料。R0 的 30 张训练图和 YOLO、PaddleOCR 训练视图齐全。40 款锁定图和参考答案留在独立评估档案，未接入时禁用实机重放。复算账本不会启动推理。

下面 M1–M6 的 `8811` 链接指向原开发环境。交付版的 [8841 进化账本](http://127.0.0.1:8841/?tab=ledger)、[反馈队列](http://127.0.0.1:8841/?tab=queue) 与 [模型部署](http://127.0.0.1:8841/?tab=models) 使用独立状态和端口。

## M6 · 封存、锁定评估与历史重放

[本机进化账本](http://127.0.0.1:8811/?tab=ledger) · [历史重放](http://127.0.0.1:8811/?tab=ledger&view=replay) · [离线账本](evidence/m6/index.html) · [操作说明与归因](docs/M6-封存与历史重放.md) · [25 个配置的明细](evidence/m6/ledger.csv) · [九组配对](evidence/m6/paired.csv)

**锁定测试结论**　同轮、同种子、相同加图预算下，反馈选样在前两轮的字段 F1 均值分别领先 2.77 和 2.90 个百分点。预先指定的 R3 主对照为 **−0.11 个百分点**，95% 商品配对区间为 **[−1.94，+2.03]**。3 个种子中 1 个提高、2 个下降。在这 40 款测试商品上，现有结果支持阶段性收益，不能证明反馈组持续优于分层随机组。

| 轮次 | 每套训练图 | 随机组 A 字段 F1 | 反馈组 B 字段 F1 | B − A，百分点 |
|---|---:|---:|---:|---:|
| R0 | 30 | 77.55% | 77.55% | 共享起点 |
| R1 | 50 | 77.82% | 80.59% | +2.77 |
| R2 | 70 | 76.72% | 79.61% | +2.90 |
| R3 | 90 | 79.52% | 79.41% | −0.11 |

- **实际识别版本**为 M5 已选定的 R1-B17 原生 GPU。30 款验证商品上的字段 F1 为 82.03%，40 款锁定测试商品上为 79.40%。已冻结发布决定，没有根据测试成绩换模型。
- **现场演示**可双击 [M6-启动工作台.cmd](M6-启动工作台.cmd)，切换「等预算对照」「误差归因」「精度与时延」「历史重放」。[M6-重放历史模型.cmd](M6-重放历史模型.cmd) 会加载原版 R0-17 权重重新识别 40 张图。停机可使用 [M6-停止工作台.cmd](M6-停止工作台.cmd)。
- **复现核对**已完成 [R0-17 独立复训](evidence/m6/reproduction.json)及[锁定集重放](evidence/m6/replay.json)。原版和复训副本的双权重逐字节相同。重放字段 F1 为 75.69%，原始预测、命中与错项均一致。`outputs/M6-历史模型-M0-s17.zip` 归档了权重、配置、代码、字典与数据清单，训练照片及测试答案留在开发机运行目录。
- **离线复算**可使用 [M6-离线核查.cmd](M6-离线核查.cmd) 或 `python -B scripts/audit_m6.py`。完整解压 `outputs/M6-离线核查包.zip` 可单独浏览。现场推理另需本机依赖和实际模型。查看[封存清单](evidence/m6/seal.json)、[阶段回执](evidence/m6/milestone.json)和[软件测试](evidence/m6/checks/final-software.json)。
- **本机验收**共 500 项测试通过，零跳过。已用 [GPU 历史版](evidence/m6/checks/browser-replay.json)和 [W16 正逆序](evidence/m6/checks/cpu-replay.json)做独立重放。已完成的正式试次只读校验，若文件丢失请恢复原备份。答辩设备和干净目录移交由 M7 实测。

## M5 · 部署、轻量化与增量自检

[本机识别](http://127.0.0.1:8811/) · [模型部署](http://127.0.0.1:8811/?tab=models) · [增量训练](http://127.0.0.1:8811/?tab=iterations) · [离线核查页](evidence/m5/index.html) · [操作与复查说明](docs/M5-部署与增量自检.md) · [验收状态](evidence/m5/milestone.json)

**部署选择为 R1-B17 原生 GPU。** 30 款验证商品上，字段 F1 从 R0-43 的 79.68% 提高到 82.03%，计量基准或单位错误均为 10 项，GPU P95 从 546.8 ms 变为 550.4 ms。20 个原生更新候选中只有这一套通过冻结门槛。这个决定与三轮策略对照的统计结论分开。40 款锁定商品在 M6 封存完成后统一评估。

- 开发机双击 [M5-启动工作台.cmd](M5-启动工作台.cmd)。在「模型部署」查看版本与回滚记录，在「反馈队列 → 增量训练」查看任务。关闭时运行 [M5-停止工作台.cmd](M5-停止工作台.cmd)。启动时恢复最近的持久部署，保留历史请求。
- [CPU 对照](evidence/m5/cpu.csv)固定 4 线程、批量 1。W16 补测的双模型体积为 20.68 MiB，P95 为 1020.1 ms，对照原生 CPU 分别减少 47.97% 和 69.43%，字段 F1 同为 82.03%。INT8 的字段 F1 降至 69.26%，已拒绝上线。[240 条逐图计时](evidence/m5/timings.csv)来自同一批 30 张验证图。
- [隔离自检](evidence/m5/smoke.json)以一款合成包装跑通反馈、公开 API 回读、50 → 51 张训练快照、实际双模型微调与拒绝上线。生成器提供参考框和文字，人工复核计数为 0。正式反馈、三轮对照和当前模型均未被改写。
- 双击 [M5-离线核查.cmd](M5-离线核查.cmd) 或用 `python -B scripts/audit_m5.py` 检查摘要、逐图时延和准入。`outputs/M5-离线核查包.zip` 可单独解压查看。权重另存于本机 `outputs/M5-本机模型归档`。离线核查不执行推理。

## M4 · 三轮等预算对照

[打开离线账本](evidence/m4/index.html) · [逐轮结果与核查方法](docs/M4-三轮对照与复查.md) · [九组配对 CSV](evidence/m4/pairs.csv) · [模型版本 CSV](evidence/m4/validation.csv) · [验收状态](evidence/m4/milestone.json)

**三轮验证完成。** A 为分层随机补样，B 为 AI 逐图粗审后的反馈优先选样。成员 01 独立复核 112 张入选图。每个种子每轮各新增 20 张，检测与识别均从相同官方权重重新微调。固定 30 张验证图，40 张锁定测试图未参与。

| 轮次 | 每套训练图 | A 字段 F1 | B 字段 F1 | B − A（百分点） |
|---|---:|---:|---:|---:|
| R0 | 30 | 79.04% | 79.04% | 共享基线 |
| R1 | 50 | 77.98% | 79.17% | +1.19 |
| R2 | 70 | 77.88% | 79.83% | +1.96 |
| R3 | 90 | 76.56% | 76.55% | −0.01 |

主对照 R3 的 95% 配对重抽区间为 **[−3.79，+4.18] 个百分点**。B 组选到了更多难例，基准识别的收益被更多含量或行匹配错误抵消。本次验证没有证明反馈组有稳定优势。三轮仅控制图片数与训练配方，B 组对应图片的人工复核时间平均多约 25%。

- 查看 [M4 进度](M4-查看进度.cmd) 或打开 [M4 重放验证](M4-重放验证.cmd)。后者从存档重新推理预先指定的 R3 反馈组种子 17，不改原始成绩或服务指针。开发机需要 WSL 环境和空闲的项目显卡锁。
- 在项目根目录用 `python -B scripts/audit_m4.py` 可离线复算名单和字段分数。[模型卡](evidence/m4/model-cards.json)、[去重资产](evidence/m4/checks/unique-assets.json)、[复核记录摘要](evidence/m4/review-audit.json)和[原始数据到训练格式的核查](evidence/m4/derivatives.json)均有记录。
- M4 结束时工作台仍为 R0-43。M5 实际回滚过此版本，最终切至 R1-B17。
- 已从归档逐一重放 21 套模型，非计时结果一致。详见[逆序重放结果](evidence/m4/replayed.json)、[本机模型备份核对](evidence/m4/checks/archive.json)和[软件测试记录](evidence/m4/checks/final-software.json)。本机副本存放在 `outputs/M4-本机模型归档`，训练图片和验证材料仍保留在 WSL 运行目录。
- 本机 `outputs/M4-离线核查包.zip` 只含离线账本、匿名统计、验收凭证和核查脚本。完整解压后打开 `evidence/m4/index.html` 即可查看，网页无需联网和显卡。

## M3 冷启动与识别工作台

**2026 年 12 月 18 日已通过本机验收。** 01 已完成冷启动的 10＋20 张复核、12 张独立计时参考和 1 张回流演示图的复核。02 和 03 的两份计时回传均已合并，共 24 次操作。

[打开识别工作台](http://127.0.0.1:8811/) · [标注对照](http://127.0.0.1:8811/?tab=timing) · [模型基线](http://127.0.0.1:8811/?tab=models) · [反馈队列](http://127.0.0.1:8811/?tab=queue)

若本机入口未启动，在项目目录双击 **M3-启动工作台.cmd**。停止时用 **M3-停止工作台.cmd**。通过 **M3-查看进度.cmd** 核对训练版本、人工回传和平台当前状态。开发机须保留 WSL 运行目录。

| 成果 | 实测结果 | 记录 |
|---|---|---|
| 冷启动 | 30 张、572 个框、542 个可读文字图块。训练集与保留分区无交叉 | [起步版](evidence/m3/start.json) · [累计版](evidence/m3/prefill.json) |
| 人工计时 | 12 对中有 10 对校正更快。平均每张从 220.86 秒降至 122.54 秒。漏标 5/237 → 1/237 | [含逐图记录与限制](docs/M3-工作台与验收.md) · [统计](evidence/m3/timing-comparison.json) |
| 验证评估 | R0 的三个种子平均字段 F1 为 79.04%。演示选 R0-43，验证集字段 F1 为 79.68% | [验证表](evidence/m3/validation.csv) · [模型卡](evidence/m3/model-cards.json) |
| 演示回流 | AI 上报真实错行，同一事件重试仍为一条任务。01 修订后平台回读一致。演示图不进训练 | [回流凭证](evidence/m3/feedback.json) |
| 重放 | 归档代码和 R0-43 权重在独立目录重放 30 张验证图，非计时指标与原记录一致 | [重放核对](evidence/m3/archived-validation-replay.json) |

完整的[本机操作与验收步骤](docs/M3-工作台与验收.md)包含接口、计时偏差、记录位置与重放方法。[M3 验收状态](evidence/m3/milestone.json)和[程序测试](evidence/m3/final-software.json)分开记录。M3 没有评估锁定测试集，也尚不能判断反馈选样相对随机补样的收益。

## M2 单图闭环与分区

**M2 已于 2026 年 12 月 18 日通过本机验收。** 70 张全部完成独立人工复核，待处理 0 张，退回 0 张。30 张验证图和 40 张锁定测试图已分别封存，共 350 条核心营养字段。无需再次导入回传。

[验收结果](evidence/m2/acceptance.json) · [复核统计](evidence/m2/review-merged.json) · [封存版本](evidence/m2/reference-receipt.json) · [隔离检查](evidence/m2/seal-check.json) · [复查步骤](docs/M2-验收与复现.md)

[240 个商品组](evidence/m2/frozen-summary.json)已分为冷启动 30、候选 120、验证 30、测试 40、计时 12 和演示 8。验证与测试在 Label Studio 中[分开建项](evidence/m2/import.json)。初标来自成员 01 的 3 张和 AI 的 67 张（2 张试标及[后续 65 张](evidence/m2/initial-annotation-summary.json)）。成员 01 复核了 2 张，02 和 03 分别通过[可编辑离线工作包](docs/M2-离线复核交接.md)复核 34 张。两份回传中 40 张有修改，28 张直接通过。每张的初标人与复核人不同。

验证集只用于开发评估与准入。锁定测试集仅用于方案封存后的统一评估与重放。两套参考数据均不进入训练，测试数据不参与选样、调参、量化校准或发布选择。组长在本机 `outputs/小组离线复核/仅组长保留/复核修改记录.html` 查看逐图差异。该页含保留集内容，未纳入代码仓库。

在本机项目目录运行下列命令可复查分区、复核状态和封存文件摘要。通过时应看到 `state` 为 `verified`、`sealed` 为 `true`、`next` 为 `M3`。

```powershell
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m2 --require-complete
```

[单图回读](evidence/m2/roundtrip.json)已在真实 Label Studio 上用隔离照片 A16 核对 17 个区域、16 个文字图块和 5 行字段。程序在一次修订中纠正了两个错字，不计人工成绩。两个模拟项目的[浏览器演练](evidence/m2/browser-demo.json)和[259 项程序测试](evidence/m2/final-software.json)独立记账。

## M1 已完成的工作

**M1 已通过本机验收。** 2026 年 12 月 17 日，主环境与按锁文件重新安装的四套隔离环境分别通过 124 项检查。当时得到 572 个待筛商品，其中 328 个建议先核查。正式分区和保留集封存在 M2 完成。本仓库不读取口算题或此前课程实验的文件。

[阶段验收](evidence/m1/milestones.json) · [公开数据筛选记录](docs/M1-公开数据筛选.md) · [开发计划](docs/superpowers/plans/2026-12-16-本地开发计划.md) · [待确认内容](docs/superpowers/plans/待确认内容.md)

## 在这台电脑复查

在 **NutriLoop 文件夹** 打开 PowerShell。以下命令使用本机已安装的 Ubuntu-24.04。

```powershell
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh status
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m1
```

第一条检查依赖、权重与端口。第二条核对已保存的 GPU 运行记录和数据审计结果，运行 CPU 合成样例、临时标注服务和其他验收检查。它不会启动正式训练或改写 Git 中的原始证据。

[独立重跑](evidence/m1/refresh.json)使用相同机器的 uv 软件包缓存、公开原图和预训练文件。另建四套环境并重新解出 PaddleOCR 源码，导出的依赖清单与四份锁文件逐字节相同。复算的 6 份数据审计文件、合成字段输出和开发图块记录均与原环境一致。可查阅[重建记录](evidence/m1/rebuild.json)、[脱敏安装日志](evidence/m1/bootstrap.log.txt)和[验收测试明细](evidence/m1/test-identities.json)。尚未在另一台电脑或答辩设备上验证。

需要实际重新运行两类显卡更新、数据审计和三张图的只读识别时，使用下列命令。会更新 WSL 运行目录内的本机记录，保留仓库中的基准证据。

```powershell
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m1 --refresh
```

- 本机训练和模型推理首选 GPU。YOLO 与 PaddleOCR 各用自己的解释器，按顺序启动。只在执行任务时运行，不设后台计划。短测窗口限 5 分钟且不可跨日，程序结束释放显卡。正式训练仍采用上海时间 08–22 时、默认 6 小时且最多 8 小时的保护，完整训练调度器留到后续阶段。
- M1 显卡短测用合成数据执行两次更新。第一步后保存模型和优化器，重建模型并加载，在第二步前按键名、数据类型、形状和数值核对全部优化器张量，再比较推理输出并续训一步。短测后释放临时检查点，课程要求的历史模型留待正式训练产生。
- 业务、标注和预测预留 8811、8812、8813。标注平台只临时绑定回环地址，经公开 `/health` 核验后退出，未创建标注任务。FastAPI 只验证本地测试请求。尚未完成平台导入与回读、前端或在线发布。
- 运行根目录为 WSL 中的 `~/nutri-loop`，可通过 `NUTRI_HOME` 覆盖。`env` 保存四套环境，`weights` 与 `vendor` 保存官方文件，`data/sources` 保存原始素材，`audit` 保存本机重放记录，`audit/logs` 保存详细日志。仓库 `evidence/m1` 只保存可供检查的记录、公开对象键与摘要。

## 逐项核对

| 两步合成短测 | 首步更新张量 | 重载后更新张量 | 保存与重载的优化器张量 | 推理最大绝对差 |
|---|---:|---:|---:|---:|
| YOLO11n | 215 | 226 | 255 个，摘要一致 | 0 |
| PP-OCRv5 移动识别 CTC 分支 | 580 | 575 | 2,328 个，摘要一致 | 0 |

上表计算发生变化的模型参数张量数。两次运行分别比对各自检查点保存与恢复时的状态，无需假定两次独立训练的浮点结果完全相同。

| 范围 | 已验证的行为 | 打开记录 |
|---|---|---|
| 本机资源 | Windows + WSL2 Ubuntu 24.04，Python 3.12.3，RTX 4070 Ti SUPER。检测使用 PyTorch 2.8.0 CUDA 12.8 与 Ultralytics 8.4.171。识别使用 Paddle 3.2.2 CUDA 12.6、PaddleOCR 3.3.2 代码与 PP-OCRv5 移动识别 CTC 分支 | [主机与 GPU](evidence/m1/host.json) · [依赖锁](locks/) · [来源和摘要](configs/assets.json) |
| 本地平台 | Label Studio CE 1.23.2 的健康检查成功且退出，FastAPI 测试请求成功，ONNX Runtime 导入成功 | [平台记录](evidence/m1/platform.json) |
| 数据 | 原始记录 4,559 条，初步关联组 4,478 个。592 张有中文五项线索的图里，20 张开发抽看，572 张待筛，328 张建议先复核 | [来源](evidence/m1/sources.csv) · [许可](evidence/m1/rights.csv) · [质量](evidence/m1/quality.json) · [抽查](evidence/m1/sample-review.csv) · [待筛](evidence/m1/screening.csv) |
| 文字 | 3 张开发图共 48 个指定区域。原始识别器输出有 47 项和 AI 目视笔记一致。单位误读进入规则测试 | [图块](configs/dev_cells.json) · [逐项记录](evidence/m1/dev-cells.json) |
| 结构化 | 16 个合成文字区域全部转写正确时，交换两行含量，主字段 F1 从 1.00 变为 0.60。每份质量不明或仅有体积时不换算为每百克 | [结果](evidence/m1/synthetic-fields.json) · [实现](nutri/fields/) · [测试](tests/test_fields.py) |

**评估口径**　按图像和营养素匹配，计量基准、比较符、数值、单位也必须相同，错值产生一项误报和一项漏报。未确认的可读项计漏报，确实没有的字段和无法读清的参考分开处理。NRV% 单独评估。文字比较使用 Unicode NFKC、忽略空白、保留大小写。没有有效分母时记录空值。上述数据仅用于工程验收，无正式 mAP、OCR 准确率、时延或进化结论。

**复核补测**　初版 104 项检查后新增 20 个反例。全角数字间的空白、含量与百分比的行号冲突会触发复核。同一商品或近似图组继承的隔离标记也会阻止使用。验收时按[固定测试清单](configs/m1-tests.txt)核对实际收集和通过的每个测试编号，并用原始图块顺序、类别、目视笔记和预测文字复算 48 条结果。

## 新建运行目录

在 WSL 的项目根目录执行。需要 Linux x86-64、Python 3.12、uv、curl、Git 和可用的 WSL NVIDIA 驱动。首次取得依赖、模型和公开训练数据需要联网。本机四个环境的文件合计约 15 GiB，数据目录约 1.9 GiB，另需为权重、缓存与临时文件预留空间。不要把运行目录指向其他项目。

```bash
bash scripts/lab.sh bootstrap
bash scripts/lab.sh fetch data
bash scripts/lab.sh public --online
bash scripts/lab.sh m1 --refresh
```

`bootstrap` 使用[阿里云 PyPI 镜像](https://mirrors.aliyun.com/pypi/simple)和识别环境锁文件中的 Paddle 官方安装包。可通过 `UV_DEFAULT_INDEX` 为这次安装指定其他镜像，uv 会根据软件源分别缓存文件。脚本不改变系统级设置。已有完整缓存和模型文件时，可用 `UV_OFFLINE=1 bash scripts/lab.sh bootstrap` 重建 Python 环境。未准备权重或数据的机器仍要先获取对应文件。

模型分别来自 [YOLO11](https://docs.ultralytics.com/models/yolo11/) 和 [PaddleOCR 识别模型](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html)。官方代码标签、训练权重、字典和训练分片均有摘要。`public --online` 只按冻结清单补齐缺失对象，核验已有文件。远端缺失或内容改变时需取得允许使用的原版本，不会悄悄替换历史文件。

单项入口均为 `bash scripts/lab.sh <命令>`，可在 WSL 中直接执行。

| 命令 | 用途 |
|---|---|
| `doctor` | 前台执行两个 GPU 更新与恢复检查。显卡不可用时显式失败。可另用 `doctor --device cpu` 单独诊断 CPU，不能代替 GPU 验收 |
| `platform` | 临时启动 Label Studio 并检查 FastAPI |
| `public` | 离线核对本批公开对象，重新获取时显式使用 `--online` |
| `audit --gallery` | 复算公开数据清单，仅把已隔离的 40 张样例预览输出到 `outputs/m1`。不要转发预览中的原始背景信息 |
| `read-cells` | 数据审计完成后，在 GPU 上只读识别 48 个开发区域 |
| `fields` | 仅运行合成五行样例，输出 `audit/synthetic-fields.json` |
| `test tests/test_fields.py` | 单独运行字段测试。完整验收请用 `m1`，它会核对 GPU 记录、逐条比对测试编号，并拒绝跳过项 |

## M1 完成时确定的后续工作

先用隔离开发样例验证一次 Label Studio 公开 API 导入、修正、回读和格式转换，再组织人工筛图，检查语言、完整性、表数、近重复、敏感背景和可读性。正式筛选和复核由小组安排。确认真实可用数量后再冻结分区。开发图、官方保留冲突、计时与演示样本不得混进盲评。M1 不要求提交实验报告。
