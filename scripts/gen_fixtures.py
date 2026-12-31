#!/usr/bin/env python3
"""Regenerate /tmp reference fixtures for rsrknn tests (run on the T6 board).

Creates:
  /tmp/mobilenet_ref.bin      final logits for demo_input() on mobilenetv2-12.onnx
  /tmp/mn_ref/<name>.bin      every intermediate tensor output of mobilenetv2-12.onnx
  /tmp/rsrknn_ops.onnx        small op-coverage test model
  /tmp/rsrknn_ops_ref.bin     intermediate reference tensors (load_refs format)
"""
import os, struct
import numpy as np

MASK64 = (1 << 64) - 1

def demo_input():
    n = 3 * 224 * 224
    s = 0x123456789ABCDEF0
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s ^= (s << 13) & MASK64
        s ^= s >> 7
        s ^= (s << 17) & MASK64
        out[i] = ((s % 2001) - 1000) / 1000.0
    return out.reshape(1, 3, 224, 224)

def gen_mobilenet(model_path):
    import onnx
    import onnxruntime as ort
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    x = demo_input()
    in_name = sess.get_inputs()[0].name
    out = sess.run(None, {in_name: x})[0].astype(np.float32).ravel()
    assert out.size == 1000
    out.tofile("/tmp/mobilenet_ref.bin")
    print("wrote /tmp/mobilenet_ref.bin")
    # intermediates: promote every intermediate value_info to a graph output
    import onnx.shape_inference
    m = onnx.shape_inference.infer_shapes(onnx.load(model_path))
    have = {o.name for o in m.graph.output}
    names = []
    for vi in list(m.graph.value_info) + list(m.graph.output):
        if vi.name not in have:
            m.graph.output.append(vi)
            have.add(vi.name)
        names.append(vi.name)
    tmp = "/tmp/mobilenet_all_outputs.onnx"
    onnx.save(m, tmp)
    try:
        sess2 = ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])
        outs = sess2.run(names, {in_name: x})
        os.makedirs("/tmp/mn_ref", exist_ok=True)
        count = 0
        for name, val in zip(names, outs):
            if isinstance(val, np.ndarray) and val.dtype in (np.float32, np.float16):
                val.astype(np.float32).ravel().tofile(f"/tmp/mn_ref/{name}.bin")
                count += 1
        print(f"wrote /tmp/mn_ref/*.bin ({count} tensors)")
    except Exception as e:
        print("mn_ref generation skipped:", e)

def gen_ops():
    import onnx
    from onnx import helper, TensorProto, numpy_helper as nh
    rng = np.random.default_rng(7)
    inits = []
    nodes = []
    def init(name, arr):
        inits.append(nh.from_array(np.asarray(arr), name=name))
    # weights
    init("w1", rng.normal(0, 0.2, (8, 4, 3, 3)).astype(np.float32))
    init("b1", rng.normal(0, 0.1, (8,)).astype(np.float32))
    init("w2", rng.normal(0, 0.2, (8, 4, 3, 3)).astype(np.float32))
    init("b2", rng.normal(0, 0.1, (8,)).astype(np.float32))
    init("bn_scale", rng.uniform(0.5, 1.5, (8,)).astype(np.float32))
    init("bn_b", rng.normal(0, 0.1, (8,)).astype(np.float32))
    init("bn_mean", rng.normal(0, 0.1, (8,)).astype(np.float32))
    init("bn_var", rng.uniform(0.5, 1.5, (8,)).astype(np.float32))
    init("pads", np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64))
    init("roi", np.array([], dtype=np.float32))
    init("scales", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32))
    init("w3", rng.normal(0, 0.3, (16, 8)).astype(np.float32))
    init("scale_c", rng.uniform(0.5, 1.5, (1, 10, 8)).astype(np.float32))
    init("bias_c", rng.normal(0, 0.2, (1, 10, 8)).astype(np.float32))
    init("shape1", np.array([1, 8], dtype=np.int64))
    init("w4", rng.normal(0, 0.5, (8, 4)).astype(np.float32))

    nodes.append(helper.make_node("Conv", ["x", "w1", "b1"], ["c1"], pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Relu", ["c1"], ["r1"]))
    nodes.append(helper.make_node("BatchNormalization", ["r1", "bn_scale", "bn_b", "bn_mean", "bn_var"], ["bn"], epsilon=1e-5))
    nodes.append(helper.make_node("Pad", ["bn", "pads"], ["pd"], mode="constant"))
    nodes.append(helper.make_node("MaxPool", ["pd"], ["mp"], kernel_shape=[2, 2], strides=[2, 2]))
    nodes.append(helper.make_node("Conv", ["x", "w2", "b2"], ["c2"], pads=[1, 1, 1, 1]))
    nodes.append(helper.make_node("Relu", ["c2"], ["r2"]))
    nodes.append(helper.make_node("Pad", ["r2", "pads"], ["pd2"], mode="constant"))
    nodes.append(helper.make_node("MaxPool", ["pd2"], ["mp2"], kernel_shape=[2, 2], strides=[2, 2]))
    nodes.append(helper.make_node("Concat", ["mp", "mp2"], ["cc"], axis=1))
    nodes.append(helper.make_node("Resize", ["cc", "roi", "scales"], ["rsz"], mode="nearest"))
    nodes.append(helper.make_node("Sigmoid", ["rsz"], ["sg"]))
    nodes.append(helper.make_node("Transpose", ["sg"], ["tp"], perm=[0, 2, 3, 1]))
    nodes.append(helper.make_node("ReduceMean", ["tp"], ["rm"], axes=[2], keepdims=0))
    nodes.append(helper.make_node("MatMul", ["rm", "w3"], ["mm"]))
    nodes.append(helper.make_node("Softmax", ["mm"], ["sm"], axis=2))
    nodes.append(helper.make_node("Mul", ["sm", "scale_c"], ["mu"]))
    nodes.append(helper.make_node("Sub", ["mu", "bias_c"], ["sb"]))
    nodes.append(helper.make_node("LeakyRelu", ["sb"], ["lr"], alpha=0.1))
    nodes.append(helper.make_node("ReduceSum", ["lr"], ["rs"], axes=[1], keepdims=1))
    nodes.append(helper.make_node("Reshape", ["rs", "shape1"], ["rs2"]))
    nodes.append(helper.make_node("MatMul", ["rs2", "w4"], ["y"]))
    # The compiler takes graph.outputs[0] as the program output, so list "y" first.
    outputs = [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in
               ["y", "c1", "r1", "bn", "pd", "mp", "c2", "r2", "pd2", "mp2", "cc",
                "rsz", "sg", "tp", "rm", "mm", "sm", "mu", "sb", "lr", "rs", "rs2"]]
    graph = helper.make_graph(nodes, "rsrknn_ops", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])], outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    import onnx.shape_inference
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    onnx.save(model, "/tmp/rsrknn_ops.onnx")

    import onnxruntime as ort
    sess = ort.InferenceSession("/tmp/rsrknn_ops.onnx", providers=["CPUExecutionProvider"])
    x = rng.normal(0, 1, (1, 4, 8, 8)).astype(np.float32)
    names = ["c1", "r1", "bn", "pd", "mp", "c2", "r2", "pd2", "mp2", "cc",
             "rsz", "sg", "tp", "rm", "mm", "sm", "mu", "sb", "lr", "rs", "rs2", "y"]
    vals = sess.run(names, {"x": x})
    ref = {"x": x}
    for n, v in zip(names, vals):
        ref[n] = v.astype(np.float32).ravel()
    with open("/tmp/rsrknn_ops_ref.bin", "wb") as f:
        f.write(struct.pack("<I", len(ref)))
        for k, v in ref.items():
            kb = k.encode()
            f.write(struct.pack("<I", len(kb)))
            f.write(kb)
            f.write(struct.pack("<I", v.size))
            f.write(v.astype("<f4").tobytes())
    print("wrote /tmp/rsrknn_ops.onnx and /tmp/rsrknn_ops_ref.bin")

if __name__ == "__main__":
    gen_mobilenet(os.environ.get("MOBILENET_ONNX", "/home/pi/projects/rknn-test/models/mobilenetv2-12.onnx"))
    gen_ops()
