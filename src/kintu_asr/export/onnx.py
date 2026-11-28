"""ONNX exports. Needs the [onnx] extra.

The graph takes `input_features` (batch, 80, 3000) float32 and returns `logits`
(batch, 1500, vocab); the batch dimension is dynamic.
"""

import inspect
import os

import torch

ONNX_TYPES = ('fp32', 'int8', 'q4')


def onnx_file(qtype: str) -> str:
    """Path inside an export folder, e.g. onnx/model_int8.onnx."""
    return f'onnx/model_{qtype}.onnx'


def export_onnx(model, path: str, opset: int = 17) -> str:
    """Export a KintuCTC in fp32.

    Load the model with KintuCTC.from_pretrained (eager attention, which traces cleanly),
    not the training model object.
    """
    import onnx

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    model = model.cpu().float().eval()
    # the TorchScript exporter: the default dynamo exporter in newer torch handles this model less reliably
    legacy = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(
        model, (torch.zeros(1, 80, 3000),), path,
        input_names=['input_features'], output_names=['logits'],
        dynamic_axes={'input_features': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=opset, **legacy,
    )
    onnx.checker.check_model(path)
    return path


def quantize_int8(src: str, dst: str) -> str:
    """int8 weights for the matrix multiplies (attention, MLP, CTC head); convolutions stay fp32."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul', 'Gemm'])
    onnx.checker.check_model(dst)
    return dst


def quantize_q4(src: str, dst: str, block_size: int = 32) -> str:
    """4-bit symmetric block weights for the matrix multiplies (MatMulNBits)."""
    import onnx
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    q4 = MatMulNBitsQuantizer(onnx.load(src), block_size=block_size, is_symmetric=True, bits=4)
    q4.process()
    q4.model.save_model_to_file(dst, use_external_data_format=False)
    return dst
