# NutriLoop 的源码、模型和数据来源

## 对应源码与许可

小组已选择以 GNU Affero General Public License 第 3 版发布本项目的程序和基于 Ultralytics YOLO 的衍生部分。项目附上对应源码和 [完整许可正文](LICENSE)，不提供担保。接收人可以在同一份解压目录内取得程序、构建脚本、依赖锁、模型说明和训练实现。第三方原件保留各自署名与许可。图片及其衍生标注的共享条款另见下文。没有要求把个人上传或服务登录资料一起分发。

| 组件 | 对应版本和出处 | 随附材料与修改 |
|---|---|---|
| Ultralytics YOLO11n | [许可说明](https://www.ultralytics.com/license) · [Ultralytics 8.4.171](https://pypi.org/project/ultralytics/8.4.171/) · [官方初始权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | AGPL-3.0。交付目录 `third_party/ultralytics-8.4.171` 提供经安装记录校验的 Python 代码、配置和构建用脚本。未打包无关示例图片。项目改为五类检测，重训并导出原生、FP32、静态 INT8 和 W16 变体。见 `nutri/train/det.py` 与 `nutri/release` |
| PaddleOCR | [PaddleOCR v3.3.2](https://github.com/PaddlePaddle/PaddleOCR/tree/v3.3.2) · [PP-OCRv5 mobile rec](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec) · [Apache-2.0 正文](licenses/PaddleOCR-Apache-2.0.txt) | PaddlePaddle Authors。保留所用源码、字典及模型配置，省略不用的图片和其他字典。以官方参数初始化，微调 CTC 识别分支并转换推理格式。确切下载地址、版本和散列见 `configs/assets.json` 和 `locks/rec.txt` |
| Label Studio CE | [HumanSignal / Label Studio](https://github.com/HumanSignal/label-studio) · [开源发行版](https://pypi.org/project/label-studio/1.23.2/) | Apache-2.0。通过依赖锁单独安装，仅使用其公开 CLI、HTTP API 和预测后端协议。没有随附平台数据库或已有账号 |
| Vue 3 | [Vue 3.5.22](https://github.com/vuejs/core/tree/v3.5.22) · [MIT 正文](licenses/Vue-MIT.txt) | Yuxi (Evan) You 与贡献者。项目界面源码在 `web`，生产资源由 Vite 本地编译 |
| Lucide | [Lucide](https://lucide.dev/license) · [许可正文](licenses/Lucide-ISC-MIT.txt) | 使用 lucide-vue-next 0.544.0，保留 Lucide、Feather 的 ISC 与 MIT 许可 |
| 其他运行库 | [PyTorch](https://github.com/pytorch/pytorch) · [PaddlePaddle](https://github.com/PaddlePaddle/Paddle) · [ONNX Runtime](https://github.com/microsoft/onnxruntime) · [FastAPI](https://github.com/fastapi/fastapi) | 项目将依赖版本固定到 `locks` 和 `package-lock.json`。Python 环境、驱动及 CUDA 运行库由接收方的环境安装，不整体复制开发环境或依赖缓存。原许可见各发行包 |

`delivery/materials.json` 逐项登记运行材料与摘要。`DELIVERY.json` 中的 `project` 表示本项目生成或拥有的文件，`frontend` 表示附第三方声明的本地构建产物，均不取代上述许可。位于 `payload` 的内容按 SHA-256 去重，独立安装后按 `runtime/` 后的路径恢复。

## 公开商品图、裁剪与标注

本项目训练和评估使用 **Open Food Facts contributors** 提供的 [Open Food Facts Images](https://registry.opendata.aws/openfoodfacts-images/)，原始访问日期为 2026 年 12 月 16 日。版本固定为 `7b9391b63eba5dabd0d14608065ae79484da225be9206f14785ff25551778247`。随附的处理后图片、文字裁剪和对应结构化标签按 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.zh-hans) 提供。保留署名、原链接、许可与修改说明，改编时继续按相同方式共享。原品牌及商标归相应权利人所有，并未表示其为本项目背书。

- `delivery/media.csv` 给出 180 款非测试商品的原对象地址、原始和处理后摘要、转正方式、遮盖记录、来源及交付状态。由原图经过方向校正、移除元数据、PNG 转码，训练视图另有按审核框裁剪、转写和 YOLO 坐标转换。AI 辅助的候选粗审和真人复核分开记录。
- 交付前针对这些图片另做背景检查。五张因旁人、位置提示、直播人像、手臂标记或设备水印保留在本机，不附相应图片和裁剪。通过检查的是 139 张训练图、29 张验证图和 7 张演示图，另有 2,459 份不同的 OCR 裁剪。共享许可不消除其他隐私或权利限制，背景缩览检查也不能保证发现所有潜在信息。
- 另有 8 张未入选的候选商品图和 12 张计时图不随包分发。40 张锁定测试图和参考答案不随包提供，现场重放依赖已获授权的独立评估档案。分区身份与校验摘要仅用于隔离及追溯，不能充当测试答案。
- 标注平台存储、工作台原上传文件、成员操作归档、会话令牌与缓存不交付。新安装自行在本机生成独立的标注项目和服务凭据。`evidence/m5/fixture.png` 是本项目生成的合成自检图，`docs/m2-examples` 是合成练习界面截图，均不计入公开商品成绩。

各项早期来源的调查记录在 [M1 权利清单](evidence/m1/rights.csv)。未采用的候选公开数据集不因出现在说明里而成为训练材料。
