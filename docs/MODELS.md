# 模型记录

- OpenCV：无模型权重。
- STRAIDR（EraseNet 改进路线）：https://github.com/zdyshine/Baidu-netdisk-AI-Image-processing-Challenge-handwriting
  - 源码固定提交：536212e958189de2b855483fce7fe4909af5db9a
  - 权重：STE_idr_best.pdparams，约 86.8 MB，https://github.com/zdyshine/Baidu-netdisk-AI-Image-processing-Challenge-handwriting/releases/tag/checkpoints
  - 上游未找到明确 LICENSE，权重再分发授权未确认；本仓库不复制源码或权重。用户仅在确认来源及使用条件后自行执行安装。Paddle 旧格式权重应仅从可信来源加载。
  - 安装生成本地 SHA256 记录（非作者签名），推理前校验；不虚构已确认的发布者校验值。
  - Python 3.11、独立 PaddlePaddle 2.6.2 CPU 环境；Windows 使用 protobuf 3.20.2，其他系统保留 3.20.3；CI 在 Windows 和 Linux 上分别安装 AI 环境并运行真实权重冒烟测试；模型 num_c=96，RGB [0,1] 输入，第四个输出为修复图，第五个为手写识别分数：compute_mask.py 存储 clean=1，但 loss/Loss.py 的训练目标是 1-mask，故直接使用 mean(mm) 而非 1-mean(mm)。models/sa_aidr.py 已 Sigmoid，loss 又调用 Sigmoid，分数未经概率校准。默认 UI 为完整输出，保护模式按 score>=threshold 合成。
  - 256/512/768/1024 分块、快速模式64像素上下文，默认不整页缩放。快速模式采用边缘填充；上游风格采用反射填充和水平翻转平均，512 分块的 halo=106（步长300），256 分块仍 halo=64。它参考 test.py，但不是完整比赛复现：未使用第二模型、未实现 predict.py 的四向增强及大图策略。
  - GPU 候选：Windows Python 3.11，独立 .venv-ai-gpu，PaddlePaddle GPU 3.3.0 / CUDA 12.9（[官方安装说明](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip.md)）。共用同一权重及源码。安装成功且 512×512 FP32 实际 CUDA 前向通过才写验证标记；未验证时自动使用 CPU。显存不足或实际 GPU 推理失败会报告错误，不偷偷降级。GPU CI 硬件未提供，需本机验收。
  - 真实样本品质、性能及 Android/ONNX 尚未验证。
- STRnet2：同一上游固定提交的 models/sa_gan.py，STRnet2(3)，发布权重 STE_str_best.pdparams（75.5 MB），与 STRAIDR 共用训练损失和第五输出分数语义。独立 manifest 和 GPU 验证标记；setup_strnet2.bat 复用已安装环境、下载官方 release 权重并进行真实前向测试；不再分发源码/权重，授权仍未确认。CI 用 CPU 验证，CUDA、768/1024 实际品质及显存由本机验证。双模型融合及其他候选待实测。

- CPU/GPU 共用源码目录。重复安装会先识别并清理旧版本推理产生的未跟踪 __pycache__/*.pyc；其他源码修改或未跟踪文件仍拒绝并显示具体路径。推理和冒烟测试禁止生成 Python 字节码缓存，不需要重新下载权重或升级 pip。
