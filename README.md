# KitsuneScan.Lab

KitsuneScan 的本地去手写技术验证平台。支持 OpenCV 彩笔擦除和实验性 STRAIDR 本地 AI 手写擦除，不包含 Android 或外部 API。

## Windows 启动

1. 安装 64 位 Python 3.11（确保 Python Launcher `py` 可用）。
2. 下载或克隆本仓库，双击 `start.bat`。首次联网安装依赖，随后浏览器自动打开本地页面（默认 7860，其他程序占用时自动换端口）。
3. 黑笔优先：先安装 Git，阅读 docs/MODELS.md，双击 `setup_ai.bat`（联网下载独立 AI 环境、指定版本源码和权重，并实际运行 CPU 冒烟测试）。安装完成后启动界面，选择默认 AI 引擎；彩笔可直接选择 OpenCV，不需安装 AI。
4. 选择一张或多张 PNG/JPEG/WebP，选择红笔/蓝笔、强度，执行处理。下拉选择结果页，共同调整中心和缩放查看细节。
5. 下载结果 ZIP 或打开本地 `results/`。每页包含原始解码图、结果 PNG、擦除 Mask、实际修改 Mask 和 JSON；输入文件不会被覆盖。

首次安装完成后无需网络。启动脚本仅在依赖文件变化时重新安装；手动删除 .venv 可重建环境。

手动启动（PowerShell）：

    py -3.11 -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe app.py

测试：`python -m pytest -q`（在已安装依赖的环境内）。

## 注意

- 颜色分离无法区分彩色印刷与同色手写，黑笔、铅笔请选择 AI，实际画质尚待真实样本验证。
- 遮挡的印刷内容不可保证恢复，擦除可能导致断线；请检查原图和实际修改 Mask。
- 默认输出保持解码并校正 EXIF 方向后的像素尺寸，缩小选项会降低输出像素尺寸，PNG 无损；不保证保留所有原始元数据或 DPI。
- 不会自动上传扫描图片；本地 Web 服务只监听 127.0.0.1。Gradio 使用本地临时缓存；敏感扫描完成后自行清理 results 和临时文件。
- 不将私人样本、模型权重、实验结果上传到公开仓库。

详见 [设计](docs/DESIGN.md)、[实验记录](docs/EXPERIMENTS.md)、[模型记录](docs/MODELS.md)。

AI 界面默认完整模型输出，便于评估模型本身；另可选仅在识别 Mask 内修改的保护模式。默认原始分辨率下，512 像素重叠分块不降低原始像素尺寸；256 可降低内存但可能影响效果。CPU 可能很慢，每页最长 30 分钟。模型源码/权重不随本项目分发。安装后离线推理。

处理过程中显示当前页、加载模型、已完成分块、累计耗时、当前页剩余推理时间估算及导出阶段。估算基于已完成分块，不包含后续页及文件写入；模型加载和单个分块内部无法提供更细的进度。

重新双击 start.bat 会结束同一仓库目录的旧服务及残留的 AI 图片处理进程，未完成的任务会中断，已保存的结果和原图不删除。也可双击 stop.bat 停止该目录下的服务和推理；正常退出会清理已启动的推理子进程。关闭浏览器标签并不会停止后台服务。清理不按端口或 Python 名称批量杀进程；若权限不足无法确认进程身份，则不强制结束。

## 性能设置与 GPU 验证（Windows）

- 可选执行 setup_ai_gpu.bat 安装 PaddlePaddle 3.3.0 CUDA 12.9 GPU 环境（需兼容 NVIDIA 驱动、足够显存和联网下载）；通过 512 像素真实模型前向验证后，重启 start.bat。已有 CPU 环境不变，无需重复下载权重。GPU 验证失败时继续使用 CPU。
- 自动模式优先已验证 GPU，显式 CPU/GPU 可选。CPU 线程可选自动/1/2/4/6/8/12/16/20，实际加速依赖硬件及算子。GPU 保持 FP32、单模型、逐块处理；GPU 运行失败不自动重跑 CPU。
- 最长边默认原始，可选 2400/1600/1200。缩小后的结果、Mask 与 original.png 同尺寸；额外保存 source_original.png，原始文件不变，不将放大结果冒充高清。
- 网页「取消当前处理」结束正在运行的批次，AI 子进程被终止，已完成页保留并生成 ZIP；OpenCV / 文件写入在阶段边界响应。结果表与 JSON 记录设备及耗时，JSON 另记录 CPU 请求线程数、Paddle 版本和尺寸。关闭整个服务仍可使用 stop.bat。
- GPU 实机集成测试（PowerShell，主环境安装后）：

      $env:KITSUNESCAN_REAL_AI = "1"
      $env:KITSUNESCAN_REAL_AI_DEVICE = "gpu"
      .venv\Scripts\python.exe -m pytest -q -s tests/test_ai_integration.py

  CI 使用 CPU，不代表 RTX 5070 已完成验证。

## 画质诊断

- 识别分数方向已按上游训练目标修正（高分表示手写，不是校准概率）。历史结果的 Mask 不应直接与新版比较。
- 每次 AI 处理保存 ai_raw.png（未进行保护合成的模型结果）、score.png（灰度分数）、score.npy（原始浮点分数）。诊断图可切换查看；OpenCV 没有这些 AI 诊断图。
- 快速模式为单次推理，上游风格为反射填充＋水平翻转平均，通常更慢；均为独立单模型实验，不是原版双模型融合。
- 可选光照均衡，仅修改模型输入并保存 model_input.png；默认关闭。保护模式仍以处理前图为基准，均衡后的修复块可能有色差。真实照片效果需人工比较，不能保证擦除正确。
