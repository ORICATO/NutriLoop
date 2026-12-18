"""Reduced storage must never silently change the model input or compute precision."""

import numpy as np
import pytest


def test_half_storage_keeps_float_program_and_only_packs_static_weights(tmp_path):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper

    from nutri.release.half import pack

    w = np.random.default_rng(2).standard_normal((128, 128)).astype(np.float32)
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 128])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 128])
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"])],
        "graph",
        [x],
        [y],
        [numpy_helper.from_array(w, name="W")],
    )
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    raw = tmp_path / "fp.onnx"
    dest = tmp_path / "packed.onnx"
    onnx.save(m, raw)
    info = pack(raw, dest)
    assert info["packed_params"] == 128 * 128 and dest.stat().st_size < raw.stat().st_size * 0.55
    assert onnx.load(str(raw)).graph.initializer[0].data_type == TensorProto.FLOAT
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    run = ort.InferenceSession(str(dest), opts, providers=["CPUExecutionProvider"])
    assert run.get_inputs()[0].type == "tensor(float)"
    test = np.ones((1, 128), dtype=np.float32)
    assert np.allclose(
        run.run(None, {"X": test})[0], test @ w.astype(np.float16).astype(np.float32), atol=1e-4
    )
    with pytest.raises(ValueError):
        pack(raw, raw)
