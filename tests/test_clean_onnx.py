"""Exercise the Document ONNX export boundary with a small, valid graph."""

from types import SimpleNamespace

import onnx
import torch
from onnx import TensorProto, helper

from debrailler_train import clean_export


def test_onnx_only_removes_path_bearing_node_traces(tmp_path, monkeypatch):
    trace = "pkg.torch.onnx.stack_trace"
    nodes = [helper.make_node("Add", ["rgb", "bias"], ["hidden"]),
             helper.make_node("Identity", ["hidden"], ["out"]),
             helper.make_node("Identity", ["out"], ["probabilities"])]
    graph = helper.make_graph(
        nodes, "test", [helper.make_tensor_value_info("rgb", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1])],
        [helper.make_tensor("bias", TensorProto.FLOAT, [1], [0.125])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.metadata_props.add(key="custom", value="retain")
    for node in model.graph.node:
        node.metadata_props.add(key="namespace", value="one/two")
    model.graph.node[2].metadata_props.add(key=trace, value="no source available")
    expected = model.graph.SerializeToString()
    for node, path in zip(model.graph.node, ["/build/machine-a/model.py", r"C:\work\model.py"]):
        node.metadata_props.add(key=trace, value=f'File "{path}", line 8, in forward')
    monkeypatch.setattr(clean_export, "build_export_module", lambda *args, **kwargs: torch.nn.Identity())
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: SimpleNamespace(model_proto=model))
    checkpoint = tmp_path / "example.pt"
    checkpoint.write_bytes(b"synthetic")
    dest = tmp_path / "printed.onnx"
    info = clean_export.export_printed_onnx(dest, checkpoint=checkpoint)
    exported = onnx.load(dest)
    onnx.checker.check_model(exported)
    assert exported.graph.SerializeToString() == expected
    metadata = {entry.key: entry.value for entry in exported.metadata_props}
    assert metadata["custom"] == "retain"
    assert metadata["debrailler.license"] == "Apache-2.0"
    assert metadata["debrailler.checkpoint.sha256"] == info["checkpoint_sha256"]
    again = clean_export.export_printed_onnx(dest, checkpoint=checkpoint, overwrite=True)
    assert again["file_sha256"] == info["file_sha256"]
