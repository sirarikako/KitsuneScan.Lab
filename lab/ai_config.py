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
