import os
from pathlib import Path

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
import gradio as gr

from lab.engines import ColorEngine
from lab.ai_engine import StraidrEngine
from lab.experiment import preview, run_batch

ROOT = Path(__file__).resolve().parent / "results"


def show_page(state, selected, x, y, zoom, kind):
    if not state or selected not in state["pages"]:
        return None, None, None
    return preview(Path(state["folder"]) / selected, x, y, zoom, kind)


def process(files, engine_name, colors, strength, dilation, threshold, mode, tile, x, y, zoom, kind):
    if not files:
        raise gr.Error("请选择图片")
    try:
        if engine_name == "straidr":
            engine = StraidrEngine(float(threshold), mode, int(tile))
            engine.python()
        else:
            if not colors:
                raise ValueError("请至少选择一种颜色")
            engine = ColorEngine(tuple(colors), int(strength), int(dilation))
        folder, rows, archive = run_batch([Path(f) for f in files], engine, ROOT)
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    pages = [r["page"] for r in rows if r["status"] == "ok"]
    state = {"folder": str(folder), "pages": pages}
    selected = pages[0] if pages else None
    table = [[r["page"], r["source_name"], r["status"], r.get("seconds"), r.get("mask_pixels"), r.get("changed_pixels"), r.get("error", "")] for r in rows]
    return state, gr.update(choices=pages, value=selected), str(archive), table, *show_page(state, selected, x, y, zoom, kind)


def build_app():
    with gr.Blocks(analytics_enabled=False, title="KitsuneScan Lab") as demo:
        gr.Markdown("# KitsuneScan Lab\n本地去手写验证 · AI 适用于黑笔等手写，结果必须与原图核对。")
        state = gr.State()
        files = gr.File(label="选择图片（最多 20 张）", file_count="multiple", file_types=["image"], type="filepath")
        engine_name = gr.Radio([("AI 黑笔 / 通用手写（STRAIDR）", "straidr"), ("OpenCV 红蓝笔", "opencv")], value="straidr", label="处理引擎")
        with gr.Row():
            threshold = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="AI 擦除概率阈值")
            mode = gr.Radio([("仅模型识别区域（保护模式）", "masked"), ("完整模型输出", "full")], value="masked", label="AI 输出模式")
            tile = gr.Radio([("512 像素", 512), ("256 像素（低内存）", 256)], value=512, label="AI 分块")
        with gr.Row():
            colors = gr.CheckboxGroup([("红笔", "red"), ("蓝笔", "blue")], value=["red", "blue"], label="擦除颜色")
            strength = gr.Slider(0, 100, value=50, step=1, label="识别强度")
            dilation = gr.Slider(0, 3, value=0, step=1, label="Mask 扩张（像素）")
        execute = gr.Button("执行处理", variant="primary")
        with gr.Row():
            page = gr.Dropdown(choices=[], label="结果页", interactive=True)
            zoom = gr.Slider(1, 8, value=1, step=1, label="同步缩放倍率")
            x = gr.Slider(0, 100, value=50, label="中心 X (%)")
            y = gr.Slider(0, 100, value=50, label="中心 Y (%)")
            kind = gr.Radio([("识别 Mask", "mask"), ("实际修改 Mask", "changed")], value="mask", label="Mask 类型")
        with gr.Row():
            original = gr.Image(label="原始图片", interactive=False, format="png")
            result = gr.Image(label="处理结果", interactive=False, format="png")
            mask = gr.Image(label="Mask", interactive=False, format="png")
        archive = gr.File(label="下载完整分辨率结果 ZIP", interactive=False)
        table = gr.Dataframe(headers=["页", "文件名", "状态", "耗时(s)", "识别像素", "修改像素", "错误"], interactive=False)
        execute.click(process, [files, engine_name, colors, strength, dilation, threshold, mode, tile, x, y, zoom, kind], [state, page, archive, table, original, result, mask], concurrency_limit=1)
        for control in (page, x, y, zoom, kind):
            control.change(show_page, [state, page, x, y, zoom, kind], [original, result, mask], queue=False)
    return demo


if __name__ == "__main__":
    build_app().launch(server_name="127.0.0.1", server_port=7860, share=False, inbrowser=True, max_file_size="40mb")
