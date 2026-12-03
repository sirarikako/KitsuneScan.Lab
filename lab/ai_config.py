from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_URL = "https://github.com/zdyshine/Baidu-netdisk-AI-Image-processing-Challenge-handwriting.git"
REVISION = "536212e958189de2b855483fce7fe4909af5db9a"
WEIGHT_URL = "https://github.com/zdyshine/Baidu-netdisk-AI-Image-processing-Challenge-handwriting/releases/download/checkpoints/STE_idr_best.pdparams"
SOURCE = ROOT / "models" / "straidr-source"
WEIGHT = ROOT / "models" / "STE_idr_best.pdparams"
MANIFEST = ROOT / "models" / "straidr.json"

GPU_READY = ROOT / ".venv-ai-gpu" / "validated.json"
GPU_VERSION = "3.3.0"
GPU_INDEX = "https://www.paddlepaddle.org.cn/packages/stable/cu129/"

STR_WEIGHT = ROOT / "models" / "STE_str_best.pdparams"
STR_MANIFEST = ROOT / "models" / "strnet2.json"
STR_GPU_READY = ROOT / ".venv-ai-gpu" / "validated-strnet2.json"
STR_WEIGHT_URL = WEIGHT_URL.replace("STE_idr_best.pdparams", "STE_str_best.pdparams")
TILE_SIZES = (256, 512, 768, 1024)


def tile_halo(tile, preset):
    return 106 if preset == "upstream" and tile >= 512 else 64
