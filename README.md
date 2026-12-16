# NutriLoop · 食品包装营养成分表识别与结构化分析

当前交付范围为 **M1 本地训练环境、公开数据筛选与可行性验证**。研究对象保持中文包装、单张营养成分表、单含量列和参考值百分比列。尚无正式训练标签，尚未划分课程测试集。本仓库不读取口算题或此前课程实验的文件。

[阶段验收](evidence/m1/milestones.json) · [公开数据筛选记录](docs/M1-公开数据筛选.md) · [开发计划](docs/superpowers/plans/2026-12-16-本地开发计划.md) · [待确认内容](docs/superpowers/plans/待确认内容.md)

## 在这台电脑复查

在 **NutriLoop 文件夹** 打开 PowerShell。以下命令使用本机已安装的 Ubuntu-24.04。

```powershell
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh status
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m1
```

第一条检查依赖、权重与端口。第二条核对已保存的 GPU 收据和数据审计结果，运行全部测试，包括 CPU 合成样例兼容性与临时标注服务健康检查。它不会启动正式训练或改写 Git 中的原始证据。

[空目录重跑记录](evidence/m1/refresh.json)显示首次完整验收通过 104 项检查。该次使用独立、初始为空的输出目录，复用了同一台电脑上的四个环境、官方模型和数据文件。换机安装与答辩设备仍待实测。

需要实际重新运行两类显卡更新、数据审计和三张图的只读识别时，使用下列命令。会更新 WSL 运行目录内的本机记录，保留仓库中的基准证据。

```powershell
wsl.exe -d Ubuntu-24.04 --exec bash scripts/lab.sh m1 --refresh
```

- 本机训练和模型推理首选 GPU。YOLO 与 PaddleOCR 各用自己的解释器，按顺序启动。只在执行任务时运行，不设后台计划。短测窗口限 5 分钟且不可跨日，程序结束释放显卡。正式训练仍采用上海时间 08–22 时、默认 6 小时且最多 8 小时的保护，完整训练调度器留到后续阶段。
- M1 显卡短测用两步合成数据，第一步更新后保存模型和优化器，重新构造模型、加载、比对推理，再更新一步。临时检查点随检查结束释放。它不能作为期末需要提交的正式历史模型。
- 业务、标注和预测预留 8811、8812、8813。标注平台只临时绑定回环地址，经公开 `/health` 核验后退出，未创建标注任务。FastAPI 只验证本地测试请求。尚未完成平台导入与回读、前端或在线发布。
- 运行根目录为 WSL 中的 `~/nutri-loop`，可通过 `NUTRI_HOME` 覆盖。`env` 保存四套环境，`weights` 与 `vendor` 保存官方文件，`data/sources` 保存原始素材，`audit` 保存本机重放记录，`audit/logs` 保存详细日志。仓库 `evidence/m1` 只保存可供检查的记录、公开对象键与摘要。

## 逐项核对

| 范围 | 已验证的行为 | 打开记录 |
|---|---|---|
| 本机资源 | Windows + WSL2 Ubuntu 24.04，Python 3.12.3，RTX 4070 Ti SUPER。检测使用 PyTorch 2.8.0 CUDA 12.8 与 Ultralytics 8.4.171。识别使用 Paddle 3.2.2 CUDA 12.6、PaddleOCR 3.3.2 代码与 PP-OCRv5 移动识别 CTC 分支 | [主机与 GPU](evidence/m1/host.json) · [依赖锁](locks/) · [来源和摘要](configs/assets.json) |
| 本地平台 | Label Studio CE 1.23.2 的健康检查成功且退出，FastAPI 测试请求成功，ONNX Runtime 导入成功 | [平台记录](evidence/m1/platform.json) |
| 数据 | 原始记录 4,559 条，初步关联组 4,478 个。592 张有中文五项线索的图里，20 张开发抽看，572 张待筛，328 张建议先复核 | [来源](evidence/m1/sources.csv) · [许可](evidence/m1/rights.csv) · [质量](evidence/m1/quality.json) · [抽查](evidence/m1/sample-review.csv) · [待筛](evidence/m1/screening.csv) |
| 文字 | 3 张开发图共 48 个指定区域。原始识别器输出有 47 项和 AI 目视笔记一致。单位误读进入规则测试 | [图块](configs/dev_cells.json) · [逐项记录](evidence/m1/dev-cells.json) |
| 结构化 | 16 个合成文字区域全部转写正确时，交换两行含量，主字段 F1 从 1.00 变为 0.60。每份质量不明或仅有体积时不换算为每百克 | [结果](evidence/m1/synthetic-fields.json) · [实现](nutri/fields/) · [测试](tests/test_fields.py) |

**评估口径**　按图像和营养素匹配，计量基准、比较符、数值、单位也必须相同，错值产生一项误报和一项漏报。未确认的可读项计漏报，确实没有的字段和无法读清的参考分开处理。NRV% 单独评估。文字比较使用 Unicode NFKC、忽略空白、保留大小写。没有有效分母时记录空值。上述数据仅用于工程验收，无正式 mAP、OCR 准确率、时延或进化结论。

## 新建运行目录

在 WSL 的项目根目录执行。需要 Linux x86-64、Python 3.12、uv、curl、Git 和可用的 WSL NVIDIA 驱动。首次取得依赖、模型及约千兆字节量级的公开训练数据需要联网。四个隔离环境在本机合计约 15 GiB，另需数据、权重、缓存与临时空间。不要把已有环境指向其他项目目录。

```bash
bash scripts/lab.sh bootstrap
bash scripts/lab.sh fetch data
bash scripts/lab.sh public --online
bash scripts/lab.sh m1 --refresh
```

`bootstrap` 建立项目内四套隔离环境，Python 包使用 PyPI 和锁文件中明确标注的 Paddle 官方源。模型分别来自 [YOLO11](https://docs.ultralytics.com/models/yolo11/) 和 [PaddleOCR 识别模型](https://www.paddleocr.ai/main/en/version3.x/module_usage/text_recognition.html)。官方代码标签、训练权重、字典和训练分片均有摘要。`public --online` 只按冻结清单补齐缺失对象，核验已有文件。远端缺失或内容改变时需取得允许使用的原版本，不会悄悄替换历史文件。全量下载耗时受网络影响。

单项入口均为 `bash scripts/lab.sh <命令>`，可在 WSL 中直接执行。

| 命令 | 用途 |
|---|---|
| `doctor` | 前台执行两个 GPU 更新与恢复检查。显卡不可用时显式失败。可另用 `doctor --device cpu` 单独诊断 CPU，不能代替 GPU 验收 |
| `platform` | 临时启动 Label Studio 并检查 FastAPI |
| `public` | 离线核对本批公开对象，重新获取时显式使用 `--online` |
| `audit --gallery` | 复算公开数据清单，仅把已隔离的 40 张样例预览输出到 `outputs/m1`。不要转发预览中的原始背景信息 |
| `read-cells` | 数据审计完成后，在 GPU 上只读识别 48 个开发区域 |
| `fields` | 仅运行合成五行样例，输出 `audit/synthetic-fields.json` |
| `test tests/test_fields.py` | 单独运行字段测试。完整验收请用 `m1`，它会指定本次 GPU 收据并拒绝跳过项 |

## 下一阶段的入口

先用隔离开发样例验证一次 Label Studio 公开 API 导入、修正、回读和格式转换，再组织人工筛图，检查语言、完整性、表数、近重复、敏感背景和可读性。正式筛选和复核由小组安排。确认真实可用数量后再冻结分区。开发图、官方保留冲突、计时与演示样本不得混进盲评。M1 不要求提交实验报告。
