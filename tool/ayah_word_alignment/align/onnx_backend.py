"""ONNX Runtime backend for the muaalem acoustic model (E8).

Exports ``obadx/muaalem-model-v3_2`` (phonemes + the E7 sifat heads) to ONNX,
optionally with int8 dynamic quantization, and runs it with onnxruntime CPU.
Used by :class:`align.phoneme_engine.PhonemeEngine` when ``onnx_path`` is set.

    python -m align.onnx_backend --out build/muaalem_int8.onnx [--fp32]

Switch policy (E8): only use the int8 model in production when, on the same
reference ayahs, start-within-100 ms drops by less than 1 point versus torch
(``eval/compare_backends.py``).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Output order of the exported graph.
HEADS = ("phonemes", "ghonna", "qalqla")


def export_onnx(model_name: str, out_path: Path, *, quantize: bool = True,
                opset: int = 17) -> Path:
    import torch
    from quran_muaalem.modeling.modeling_multi_level_ctc import (
        Wav2Vec2BertForMultilevelCTC,
    )
    from transformers import AutoFeatureExtractor

    model = Wav2Vec2BertForMultilevelCTC.from_pretrained(model_name).eval()
    proc = AutoFeatureExtractor.from_pretrained(model_name)

    class Wrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_features, attention_mask):
            heads = self.m(input_features=input_features, attention_mask=attention_mask,
                           return_dict=False)[0]
            return tuple(heads[h] for h in HEADS)

    wave = np.random.default_rng(0).normal(0, 0.05, 16000 * 4).astype(np.float32)
    feats = proc([wave], sampling_rate=16000, return_tensors="pt")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fp32 = out_path.with_name(out_path.stem + ".fp32.onnx") if quantize else out_path
    with torch.no_grad():
        torch.onnx.export(
            Wrap(model),
            (feats["input_features"], feats["attention_mask"]),
            str(fp32),
            input_names=["input_features", "attention_mask"],
            output_names=list(HEADS),
            dynamic_axes={
                "input_features": {0: "b", 1: "t"},
                "attention_mask": {0: "b", 1: "t"},
                **{h: {0: "b", 1: "f"} for h in HEADS},
            },
            opset_version=opset,
            dynamo=False,
        )
    if quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32), str(out_path), weight_type=QuantType.QInt8)
        logger.info("int8 model %s (%.0f MB)", out_path, out_path.stat().st_size / 1e6)
    return out_path


class OnnxHeads:
    """Callable: features dict (numpy) -> {head: logits [T, C]}."""

    def __init__(self, path: str | Path, threads: int = 0) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.outputs = [o.name for o in self.sess.get_outputs()]

    def __call__(self, input_features: np.ndarray, attention_mask: np.ndarray
                 ) -> dict[str, np.ndarray]:
        feeds = {}
        for i in self.sess.get_inputs():
            src = input_features if i.name == "input_features" else attention_mask
            # Feed each input in the dtype the exported graph declares.
            dt = np.float32 if "float" in i.type else (
                np.int32 if "int32" in i.type else np.int64)
            feeds[i.name] = src.astype(dt)
        res = self.sess.run(None, feeds)
        return {name: r[0] for name, r in zip(self.outputs, res)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="obadx/muaalem-model-v3_2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fp32", action="store_true", help="skip int8 quantization")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    export_onnx(args.model, args.out, quantize=not args.fp32)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
