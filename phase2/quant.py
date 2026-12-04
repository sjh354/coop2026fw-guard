import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

QUANT = "onnxruntime quantize_dynamic, QInt8 weights"
INPUTS = ("input_ids", "attention_mask")


class Wrap(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, input_ids, attention_mask):
        return self.fn({"input_ids": input_ids, "attention_mask": attention_mask})


def export_int8(fn, module, example, max_len, d):
    fp32, int8 = f"{d}/model.onnx", f"{d}/model_int8.onnx"
    wrap = Wrap(fn)
    wrap.add_module("model", module)
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", min=1, max=max_len)
    torch.onnx.export(wrap.eval(), tuple(example[k] for k in INPUTS), fp32, dynamo=True, input_names=list(INPUTS),
                      output_names=["out"], dynamic_shapes={k: {0: batch, 1: seq} for k in INPUTS}, external_data=True)
    quantize_dynamic(fp32, int8, weight_type=QuantType.QInt8, use_external_data_format=True)
    return fp32, int8


def session(path, threads=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads or torch.get_num_threads()
    sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    return lambda enc: sess.run(None, {k: enc[k].cpu().numpy() for k in INPUTS})[0]


def run_batches(run, encode, texts, batch=128):
    texts = list(texts)
    return np.concatenate([run(encode(texts[i:i + batch])) for i in range(0, len(texts), batch)])
