# KitsuneScan.Lab

KitsuneScan 的本地去手写技术验证平台。支持 OpenCV 彩笔擦除和实验性 STRAIDR 本地 AI 手写擦除，不包含 Android 或外部 API。

## Windows 启动

1. 安装 64 位 Python 3.11（确保 Python Launcher `py` 可用）。
2. 下载或克隆本仓库，双击 `start.bat`。首次联网安装依赖，随后浏览器打开 http://127.0.0.1:7860。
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
- 输出保持解码并校正 EXIF 方向后的像素尺寸，PNG 无损；不保证保留所有原始元数据或 DPI。
- 不会自动上传扫描图片；本地 Web 服务只监听 127.0.0.1。Gradio 使用本地临时缓存；敏感扫描完成后自行清理 results 和临时文件。
- 不将私人样本、模型权重、实验结果上传到公开仓库。

详见 [设计](docs/DESIGN.md)、[实验记录](docs/EXPERIMENTS.md)、[模型记录](docs/MODELS.md)。

AI 默认按模型预测 Mask 保守合成，另可选完整模型输出。512 像素重叠分块不降低原始像素尺寸；256 可降低内存但可能影响效果。CPU 可能很慢，每页最长 30 分钟。模型源码/权重不随本项目分发。安装后离线推理。

处理过程中显示当前页、加载模型、已完成分块、累计耗时、当前页剩余推理时间估算及导出阶段。估算基于已完成分块，不包含后续页及文件写入；模型加载和单个分块内部无法提供更细的进度。
