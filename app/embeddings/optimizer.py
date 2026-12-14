from __future__ import annotations

import logging
from pathlib import Path

import onnxruntime as ort

logger = logging.getLogger(__name__)


def create_ort_session(
    onnx_path: str | Path,
    *,
    num_threads: int = 4,
) -> ort.InferenceSession:
    """Create a CPU-optimized ONNX Runtime InferenceSession."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, num_threads)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def quantize_onnx_int8(fp32_path: str | Path, int8_path: str | Path) -> Path:
    """Apply dynamic INT8 quantization to an ONNX model for AVX2 CPU inference."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(fp32_path)
    dst = Path(int8_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
    )
    logger.info("Quantized ONNX model to INT8: %s", dst)
    return dst
