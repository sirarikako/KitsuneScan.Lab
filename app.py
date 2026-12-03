import os
import time
import threading
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr

from lab.engines import ColorEngine
from lab.ai_engine import StraidrEngine, stop_active_workers, gpu_validated
from lab.lifecycle import cleanup_instances
from lab.experiment import preview, run_batch

ROOT = Path(__file__).resolve().parent / "results"
_job_lock = threading.Lock()
_active_cancel = None


def cancel_current():
    with _job_lock:
        if _active_cancel is None:
            return "当前没有运行中的任务"
        _active_cancel.set()
    return "正在取消，已完成的页面会保留…"


def show_page(state, selected, x, y, zoom, kind):
    if not state or selected not in state["pages"]:
        return None, None, None
    return preview(Path(state["folder"]) / selected, x, y, zoom, kind)


def progress_reporter(progress):
    started = time.monotonic()
    tile_started = started

    def report(page, pages, stage, done, total):
        nonlocal tile_started
        now = time.monotonic()
        elapsed = int(now - started)
        label = f"第 {page}/{pages} 张 · "
        fraction = (page - 1) / pages
        labels = {"reading": "读取图片", "processing": "准备处理", "loading": "加载 AI 模型",
                  "saving": "写入 AI 输出", "exporting": "保存图片及 Mask",
                  "page_done": "本页完成", "page_error": "本页失败",
                  "archive": "生成 ZIP", "complete": "处理结束", "cancelled": "已取消"}
        if stage == "tiles":
            if done == 0:
                tile_started = now
            fraction = (page - 1 + 0.95 * done / total) / pages
            label += f"分块 {done}/{total} ({done / total:.0%})"
            if 0 < done < total:
                remaining = int((now - tile_started) / done * (total - done))
                label += f" · 本页剩余推理约 {remaining // 60:02d}:{remaining % 60:02d}"
        else:
            label += labels.get(stage, stage)
            if stage in ("saving", "exporting"):
                fraction = (page - 1 + 0.95) / pages
            elif stage in ("page_done", "page_error"):
                fraction = min(0.99, page / pages)
            elif stage == "archive":
                fraction = 0.99
            elif stage == "complete":
                fraction = 1.0
            elif stage == "cancelled":
                fraction = min(0.99, (page - 1) / pages)
        progress(fraction, desc=f"{label} · 已耗时 {elapsed // 60:02d}:{elapsed % 60:02d}")

    return report


def process(files, engine_name, colors, strength, dilation, threshold, mode, tile, device, threads, max_edge, preset, illumination, x, y, zoom, kind, progress=gr.Progress()):
    global _active_cancel
    if not files:
        raise gr.Error("请选择图片")
    with _job_lock:
        if _active_cancel is not None:
            raise gr.Error("已有处理任务运行中")
        cancel = threading.Event()
        _active_cancel = cancel
    try:
        if engine_name == "straidr":
            engine = StraidrEngine(float(threshold), mode, int(tile), device=device, threads=int(threads), preset=preset, illumination=bool(illumination))
            engine.python()
        else:
            if not colors:
                raise ValueError("请至少选择一种颜色")
            engine = ColorEngine(tuple(colors), int(strength), int(dilation))
        folder, rows, archive = run_batch([Path(f) for f in files], engine, ROOT, progress=progress_reporter(progress),
                                          max_edge=int(max_edge), cancel=cancel)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    finally:
        with _job_lock:
            _active_cancel = None
    pages = [r["page"] for r in rows if r["status"] == "ok"]
    state = {"folder": str(folder), "pages": pages}
    selected = pages[0] if pages else None
    table = [[r["page"], r["source_name"], r["status"], (r.get("performance") or {}).get("device", r.get("engine", "")),
              r.get("seconds"), (r.get("performance") or {}).get("model_load_seconds"), (r.get("performance") or {}).get("inference_seconds"),
              (r.get("performance") or {}).get("tiles"), r.get("mask_pixels"), r.get("changed_pixels"), r.get("error", "")] for r in rows]
    status = f"{'已取消' if any(r['status'] in ('cancelled', 'skipped') for r in rows) else '处理结束'} · 成功 {len(pages)}/{len(rows)} 页"
    return state, gr.update(choices=pages, value=selected), str(archive), table, *show_page(state, selected, x, y, zoom, kind), status


def build_app():
    with gr.Blocks(analytics_enabled=False, title="KitsuneScan Lab") as demo:
        gr.Markdown("# KitsuneScan Lab\n本地去手写验证 · AI 适用于黑笔等手写，结果必须与原图核对。")
        state = gr.State()
        files = gr.File(label="选择图片（最多 20 张）", file_count="multiple", file_types=["image"], type="filepath")
        engine_name = gr.Radio([("AI 黑笔 / 通用手写（STRAIDR）", "straidr"), ("OpenCV 红蓝笔", "opencv")], value="straidr", label="处理引擎")
        with gr.Row():
            threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="AI 手写识别分数阈值（非概率）")
            mode = gr.Radio([("仅模型识别区域（保护模式）", "masked"), ("完整模型输出", "full")], value="full", label="AI 输出模式")
            tile = gr.Radio([("512 像素", 512), ("256 像素（低内存）", 256)], value=512, label="AI 分块")
        with gr.Row():
            device = gr.Radio([("自动（已验证 GPU 优先）", "auto"), ("CPU", "cpu"), ("CUDA GPU", "gpu")],
                              value="auto", label="AI 推理设备")
            threads = gr.Dropdown([("自动（最多 8 物理核心）", 0)] + [(str(n), n) for n in (1, 2, 4, 6, 8, 12, 16, 20)],
                                  value=0, label="CPU 计算线程（GPU 忽略）")
            max_edge = gr.Radio([("原始分辨率", 0), ("高清 2400", 2400), ("标准 1600", 1600), ("快速 1200", 1200)],
                                value=0, label="处理最长边（缩小会降低输出分辨率）")
        with gr.Row():
            preset = gr.Radio([("快速（单次推理）", "fast"), ("上游风格（镜像填充＋水平翻转）", "upstream")],
                              value="fast", label="AI 推理方式")
            illumination = gr.Checkbox(value=False, label="实验：纸面光照均衡（仅模型输入）")
        gr.Markdown("GPU 环境：" + ("已通过安装验证" if gpu_validated() else "未验证，请运行 setup_ai_gpu.bat；自动模式使用 CPU"))
        with gr.Row():
            colors = gr.CheckboxGroup([("红笔", "red"), ("蓝笔", "blue")], value=["red", "blue"], label="擦除颜色")
            strength = gr.Slider(0, 100, value=50, step=1, label="识别强度")
            dilation = gr.Slider(0, 3, value=0, step=1, label="Mask 扩张（像素）")
        with gr.Row():
            execute = gr.Button("执行处理", variant="primary")
            cancel_button = gr.Button("取消当前处理", variant="stop")
        status = gr.Textbox(label="处理状态", interactive=False)
        with gr.Row():
            page = gr.Dropdown(choices=[], label="结果页", interactive=True)
            zoom = gr.Slider(1, 8, value=1, step=1, label="同步缩放倍率")
            x = gr.Slider(0, 100, value=50, label="中心 X (%)")
            y = gr.Slider(0, 100, value=50, label="中心 Y (%)")
            kind = gr.Radio([("识别 Mask", "mask"), ("实际修改 Mask", "changed"), ("识别分数灰度图", "score"), ("完整 AI 原始输出", "ai_raw"), ("光照均衡后的模型输入", "model_input")], value="mask", label="诊断图类型")
        with gr.Row():
            original = gr.Image(label="处理前图片", interactive=False, format="png")
            result = gr.Image(label="处理结果", interactive=False, format="png")
            mask = gr.Image(label="诊断图", interactive=False, format="png")
        archive = gr.File(label="下载处理结果 ZIP", interactive=False)
        table = gr.Dataframe(headers=["页", "文件名", "状态", "设备", "总耗时(s)", "加载(s)", "分块推理(s)", "分块数", "识别像素", "修改像素", "错误"], interactive=False)
        execute.click(process, [files, engine_name, colors, strength, dilation, threshold, mode, tile, device, threads, max_edge, preset, illumination, x, y, zoom, kind], [state, page, archive, table, original, result, mask, status], concurrency_limit=1, show_progress="full")
        cancel_button.click(cancel_current, outputs=status, queue=False, show_progress="hidden")
        for control in (page, x, y, zoom, kind):
            control.change(show_page, [state, page, x, y, zoom, kind], [original, result, mask], queue=False)
    return demo.queue()


def main():
    cleanup_instances()
    try:
        # Let Gradio search for a free port instead of forcing 7860.
        build_app().launch(server_name="127.0.0.1", share=False, inbrowser=True, max_file_size="40mb")
    finally:
        stop_active_workers()


if __name__ == "__main__":
    main()
