"""
同梱する音素遷移モデルを ONNX Runtime の CPU・CUDA 両方で実行できる演算へ変換する。
入力は v1.2.1-post3 の pydomino/onnx_model/phoneme_transition_model.onnx で、学習済みの重みはそのまま使う。

Usage: uv run --group optimize-onnx src/optimize_onnx.py <元のファイル> <出力先>
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxsim
from onnx import helper, numpy_helper


if __name__ == "__main__":
    # 層の構成・軸の順序・ヘッド数はこのモデルに固有
    original = Path(sys.argv[1]).read_bytes()
    if (
        hashlib.sha256(original).hexdigest()
        != "ce3f5d7cb39e4fec08ed0380338f10193d5e00b9d032277485fa862075191710"
    ):
        raise ValueError("Expected the original phoneme transition model.")
    model = onnx.load_model_from_string(original)
    graph = model.graph
    nodes = list(graph.node)
    constants = {value.name: numpy_helper.to_array(value) for value in graph.initializer}
    for node in nodes:
        if node.op_type == "Constant":
            constants[node.output[0]] = numpy_helper.to_array(node.attribute[0].t)

    # STFT の各周波数の実部・虚部は、窓関数を掛けた cos と -sin を係数とする1次元畳み込みで求められる
    # 元の反射パディングと窓の移動幅を維持し、基底を計算した後でモデルと同じ単精度に丸める
    stft = next(node for node in nodes if node.op_type == "STFT")
    signal, step, window, length = stft.input
    size = int(constants[length])
    bins = size // 2 + 1
    angles = 2 * np.pi * np.outer(np.arange(bins), np.arange(size)) / size
    basis = np.concatenate([np.cos(angles), -np.sin(angles)]) * constants[window]
    graph.initializer.extend(
        [
            numpy_helper.from_array(basis.astype(np.float32)[:, None, :], "dft_basis"),
            numpy_helper.from_array(np.array([0, 1, -1], dtype=np.int64), "signal_shape"),
            numpy_helper.from_array(np.array([0, 2, bins, -1], dtype=np.int64), "spectrum_shape"),
            numpy_helper.from_array(np.array([0, 0, 256], dtype=np.int64), "embedding_shape"),
            numpy_helper.from_array(np.array([0, 0, 4, 64], dtype=np.int64), "head_shape"),
        ]
    )
    index = nodes.index(stft)
    nodes[index : index + 1] = [
        helper.make_node("Reshape", [signal, "signal_shape"], ["signal"]),
        helper.make_node(
            "Conv",
            ["signal", "dft_basis"],
            ["spectrum"],
            strides=[int(constants[step])],
            kernel_shape=[size],
        ),
        helper.make_node("Reshape", ["spectrum", "spectrum_shape"], ["complex_spectrum"]),
        helper.make_node("Transpose", ["complex_spectrum"], stft.output, perm=[0, 3, 2, 1]),
    ]

    # 長い音声でも注意行列全体を GPU に保持せずに済むよう、4層とも ONNX Runtime の融合演算を使う
    # Query と Key は既にスケーリングされているので、融合演算内の倍率は 1 にする
    model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    for softmax in graph.node:
        if softmax.op_type != "Softmax":
            continue
        scores = next(node for node in nodes if softmax.input[0] in node.output)
        context = next(node for node in nodes if softmax.output[0] in node.input)
        replacement = []
        inputs = []
        for role, source in zip(("query", "key", "value"), [*scores.input, context.input[1]]):
            # Key だけは行列積のために末尾の2軸が転置されている
            axes = [0, 3, 1, 2] if role == "key" else [0, 2, 1, 3]
            name = f"{softmax.name}/{role}"
            inputs.append(name)
            replacement.append(
                helper.make_node("Transpose", [source], [name + "_heads"], perm=axes)
            )
            replacement.append(
                helper.make_node("Reshape", [name + "_heads", "embedding_shape"], [name])
            )
        output = softmax.name + "/attention"
        replacement.extend(
            [
                helper.make_node(
                    "MultiHeadAttention",
                    inputs,
                    [output],
                    domain="com.microsoft",
                    num_heads=4,
                    scale=1.0,
                ),
                helper.make_node("Reshape", [output, "head_shape"], [output + "_heads"]),
                helper.make_node(
                    "Transpose", [output + "_heads"], context.output, perm=[0, 2, 1, 3]
                ),
            ]
        )
        index = nodes.index(context)
        nodes[index : index + 1] = replacement
        nodes.remove(scores)
        nodes.remove(softmax)

    # 窓関数など、変換後に出力へつながらない定数を除外する
    required = {output.name for output in graph.output}
    retained = []
    for node in reversed(nodes):
        if required.intersection(node.output):
            retained.append(node)
            required.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(retained))
    for value in list(graph.initializer):
        if value.name not in required:
            graph.initializer.remove(value)

    # 演算の置換後に onnxsim で形状の計算を簡略化し、推論中の CPU から GPU への転送を減らす
    # onnxsim は既定でモデルの構造だけを検査する
    model, _ = onnxsim.simplify(model)
    onnx.save(model, sys.argv[2])
