"""Host-only checks for packed AMD weights. Every ONNX graph is generated here."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx.reference import ReferenceEvaluator

if __package__:
    from . import prepare
else:
    import prepare


def node(kind, output, *inputs, **attrs):
    return helper.make_node(kind, inputs, [output], **attrs)


def model(nodes, constants, *, shape=(1, 3, 4, 4), result=(1, 8, 4, 4)):
    """Use a real serialized ONNX interface, including for malformed-node tests."""
    value = helper.make_tensor_value_info
    weights = [numpy_helper.from_array(np.asarray(a, dtype=np.int64 if k == "axes" else np.float32), k)
               for k, a in constants.items()]
    graph = helper.make_graph(nodes, "generated", [value("x", onnx.TensorProto.FLOAT, shape)],
                              [value(nodes[-1].output[0], onnx.TensorProto.FLOAT, result)], weights)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8).SerializeToString()


def detector(seed, channels=8):
    nodes = [node("Conv", "stem", "x", "w", strides=[2, 2], pads=[1, 1, 1, 1]),
             node("Relu", "features", "stem"),
             node("ConvTranspose", "scores", "features", "up", "b", strides=[2, 2]),
             node("Sigmoid", "prob", "scores"), node("Identity", "out", "prob")]
    constants = dict(w=np.arange(27 * channels).reshape(channels, 3, 3, 3) / 32 - seed,
                     up=np.arange(4 * channels).reshape(channels, 1, 2, 2) - seed, b=[seed / 4])
    return model(nodes, constants, shape=(1, 3, 32, 32), result=(1, 1, 32, 32))


def recognizer(seed, *, gated=False, strides=(16, 4)):
    channels = 16 if gated else 8
    nodes = [node("Conv", "stem", "x", "w", strides=strides, pads=[1, 1, 1, 1])]
    if gated:
        nodes += [node("GlobalAveragePool", "gate", "stem"), node("Mul", "scaled", "stem", "gate")]
    nodes += [node("AveragePool", "pooled", "scaled" if gated else "stem", kernel_shape=[3, 2], strides=[3, 2]),
             node("Squeeze", "flat", "pooled", "axes"), node("Transpose", "seq", "flat", perm=[0, 2, 1]),
             node("MatMul", "logits", "seq", "classes"), node("Add", "biased", "logits", "bias"),
             node("Softmax", "prob", "biased", axis=-1)]
    constants = dict(w=np.ones((channels, 3, 3, 3)), axes=[2], bias=np.full(18710, seed / 8),
                     classes=(np.arange(channels * 18710).reshape(channels, 18710) % 19 - seed) / 8)
    return model(nodes, constants, shape=(1, 3, 48, 16), result=(1, 2, 18710))


def unit(*, share="", spatial=False):
    """One sparse expansion with a nonzero constant, a dead path and two live rows."""
    out = 128 if share == "skip" else 8
    w = np.zeros((128, 3, 1, 1))
    w[4, :, 0, 0] = [1, -2, .5]
    w[72, 1] = -1
    w[126, 2] = 8  # Unused by the projection.
    b = np.zeros(128)
    b[43], b[72] = .75, -.5
    size = 3 if spatial else 1
    p = np.zeros((out, 128, size, size))
    p[:, 4], p[1, 72], p[3, 43] = .5, -1, 2
    constants = dict(w=w, bias=b, p=p, offset=np.arange(out) / 8, sqrt2=math.sqrt(2), one=1., half=.5)
    nodes = [node("Conv", "hidden", "x", "w", "bias"),
             node("Div", "d", "hidden", "sqrt2"), node("Erf", "e", "d"),
             node("Add", "a", "e", "one"), node("Mul", "m", "a", "hidden"),
             node("Mul", "activated", "m", "half"), node("Identity", "alias", "activated"),
             node("Conv", "projected", "alias", "p", "offset", pads=[size // 2] * 4)]
    if share == "skip":
        nodes.append(node("Add", "out", "activated", "projected"))
    elif share == "branch":
        nodes.extend([node("Conv", "other", "activated", "p"), node("Add", "out", "projected", "other")])
    return model(nodes, constants, result=(1, out, 4, 4))


def unpack(graph, step, columns):
    """Read the shader's consecutive K pairs, followed by its Float2 scale/bias array."""
    rows = step.channels * (4 if step.op == "transpose" else 1)
    packed = np.frombuffer(graph.blob, "<f2", rows * columns, step.weights)
    matrix = packed.reshape(columns // 2, rows, 2).transpose(1, 0, 2).reshape(rows, columns)
    affine = np.frombuffer(graph.blob, "<f4", rows * 2, step.affine).reshape(rows, 2)
    return matrix * affine[:, :1], affine[:, 1]


class Packing(unittest.TestCase):
    def test_pair_order_scale_clamps_and_zero_filled_alignment(self):
        graph = prepare.Lower(detector(1))
        step = prepare.Instruction("conv", 0, 5)
        rows = np.array([[0, 0, 0, 0], [3.75, -2, .5, -.125], [2.**-55, -2.**-56, 0, 2.**-58],
                         [2.**108, -2.**106, 0, 0], [2.**-110, 0, 0, -2.**-111]])
        scales = [1, 2, 2.**-55, 2.**100, 2.**-100]
        biases = np.array([1/3, 1/5, -1.25, 0., 1/7])
        graph.weights(step, rows, biases)
        packed = b"".join(struct.pack("<e", rows[r, k] / scales[r])
                          for pair in (0, 2) for r in range(5) for k in (pair, pair + 1))
        affine = b"".join(struct.pack("<ff", s, b) for s, b in zip(scales, biases, strict=True))
        self.assertEqual((step.weights, step.affine), (0, 256))
        self.assertEqual(graph.blob, packed.ljust(256, b"\0") + affine)
        np.testing.assert_array_equal(unpack(graph, step, 4)[0], rows)
        self.assertEqual(graph.data([1.]), 512)
        self.assertEqual(graph.blob[296:512], bytes(216))

    def test_depthwise_filter_is_tap_major_without_pair_padding(self):
        graph = prepare.Lower(detector(1))
        step = prepare.Instruction("depthwise", 1, 2, width=3)
        graph.weights(step, np.array([[[[4, 3, 2]]], [[[1, -1, 0]]]]), np.array([.25, -.5]))
        self.assertEqual(graph.blob[:12], struct.pack("<6e", 1, 1, .75, -1, .5, 0))
        self.assertEqual(graph.blob[step.affine:], struct.pack("<4f", 4, .25, 1, -.5))

    def test_invalid_values_and_unpaired_dot_products_fail(self):
        for w, b in (([np.nan, 0], 1), ([np.inf, 0], 1), ([2.**125, 0], 1), ([0, 0], np.inf)):
            with self.subTest(w=w, b=b), np.errstate(all="ignore"), self.assertRaisesRegex(ValueError, "weight"):
                prepare.Lower(detector(1)).weights(prepare.Instruction("conv", 0, 1), np.array([w]), np.array([b]))
        with self.assertRaisesRegex(ValueError, "input channels"):
            prepare.Lower(detector(1)).weights(prepare.Instruction("conv", 0, 1), np.zeros((1, 3)), np.zeros(1))

    def test_spatial_rgb_padding_and_detector_subpixel_order(self):
        graph = prepare.Lower(detector(2)).lower()
        stem, up = graph.steps
        self.assertEqual((stem.op, stem.stride_y, stem.activation), ("conv", 2, "relu"))
        rows, _ = unpack(graph, stem, 36)
        taps = rows.reshape(8, 3, 3, 4)
        np.testing.assert_array_equal(taps[:, :, :, :3].transpose(0, 3, 1, 2), graph.constants["w"])
        self.assertFalse(taps[:, :, :, 3].any())
        self.assertEqual((up.op, up.x, up.channels, up.activation), ("transpose", 1, 1, "sigmoid"))
        rows, bias = unpack(graph, up, 8)
        for r in range(4):
            np.testing.assert_array_equal(rows[r], graph.constants["up"][:, 0, r // 2, r % 2])
        np.testing.assert_array_equal(bias, np.full(4, .5))

    def test_classifier_layout_includes_last_class_and_bias(self):
        graph = prepare.Lower(recognizer(3)).lower()
        self.assertEqual([s.op for s in graph.steps], ["conv", "pool", "classes"])
        step = graph.steps[-1]
        self.assertEqual((step.x, step.channels), (2, 18710))
        weights, bias = unpack(graph, step, 8)
        np.testing.assert_array_equal(weights.T, graph.constants["classes"])
        np.testing.assert_array_equal(bias, graph.constants["bias"])
        self.assertEqual(len(graph.blob), step.affine + 18710 * 8)

    def test_parallel_detector_branches_count_shared_bias_per_use(self):
        nodes = [node("Conv", "main", "x", "w", "b", pads=[1, 1, 1, 1]),
                 node("Conv", "col", "x", "v", "b", pads=[1, 0, 1, 0]),
                 node("Conv", "row", "x", "h", "b", pads=[0, 1, 0, 1]),
                 node("Add", "pair", "main", "col"), node("Add", "sum", "pair", "row")]
        constants = dict(w=np.ones((8, 3, 3, 3)), v=np.full((8, 3, 3, 1), 2),
                         h=np.full((8, 3, 1, 3), 4), b=np.arange(8))
        graph = prepare.Lower(model(nodes, constants)).lower()
        step, = graph.steps
        weights, bias = unpack(graph, step, 36)
        expected = np.array([[1, 3, 1], [5, 7, 5], [1, 3, 1]])
        np.testing.assert_array_equal(weights.reshape(8, 3, 3, 4)[..., :3],
                                      np.broadcast_to(expected[None, :, :, None], (8, 3, 3, 3)))
        np.testing.assert_array_equal(bias, constants["b"] * 3)
        nodes[-1] = node("Add", "sum", "pair", "col")
        with self.assertRaisesRegex(ValueError, "branch sum"):
            prepare.Lower(model(nodes, constants)).lower()


class Compaction(unittest.TestCase):
    def test_unsupported_shapes_and_nonfinite_dead_paths_must_fail_before_masking(self):
        clean = [np.zeros((128, 1, 1, 4)), np.zeros(128), np.zeros((8, 1, 1, 128)), np.zeros(8)]
        clean[0][1] = clean[2][0, 0, 0, 1] = 1.
        for i in range(len(clean)):
            broken = [a.copy() for a in clean]
            broken[i].flat[0] = np.nan
            with self.subTest(array=i), self.assertRaisesRegex(ValueError, "nonfinite"):
                prepare.compact_unit(*broken)
        for project in (np.zeros((8, 3, 3, 128)), np.zeros((8, 1, 1, 64))):
            with self.subTest(shape=project.shape), self.assertRaisesRegex(ValueError, "unit shape"):
                prepare.compact_unit(clean[0], clean[1], project, clean[3])

    def test_exact_zero_masks_naturally_keep_tiny_nonzero_channels(self):
        a, b = np.zeros((128, 1, 1, 4)), np.arange(128, dtype=np.float64) / 64 - 1
        c, d = np.zeros((4, 1, 1, 128)), np.array([1., -2., 3., -4.])
        # The live entries include values that would be zero after a naive FP16 cast.
        a[11, 0, 0, 2], c[2, 0, 0, 11] = 2.**-63, 1
        a[127, 0, 0, 0], c[1, 0, 0, 127] = -1, -(2.**-60)
        a[3] = 1  # Dynamic but unused.
        a[32] = -0.
        c[:, 0, 0, 32], c[:, 0, 0, 96] = [1, 2, -1, 3], [4, -3, 2, 1]
        originals = [x.copy() for x in (a, b, c, d)]
        (w, bias), (project, offset) = prepare.compact_unit(a, b, c, d)
        for before, after in zip(originals, (a, b, c, d), strict=True):
            self.assertEqual(before.tobytes(), after.tobytes())
        self.assertEqual((w.shape, bias.shape, project.shape), ((64, 1, 1, 4), (64,), (4, 1, 1, 64)))
        np.testing.assert_array_equal(w[:2], a[[11, 127]])
        np.testing.assert_array_equal(bias[:2], b[[11, 127]])
        np.testing.assert_array_equal(project[..., :2], c[..., [11, 127]])
        for padding in (w[2:], bias[2:], project[..., 2:]):
            self.assertFalse(padding.any())
        expected = d.copy()
        for i in (32, 96):
            expected += c[:, 0, 0, i] * (.5 * b[i] * math.erfc(-b[i] / math.sqrt(2)))
        np.testing.assert_allclose(offset, expected, rtol=1e-14)

    def test_save_whole_tiles_only_and_retain_nonempty_width(self):
        for width, live, expected in ((128, 0, 128), (128, 1, 64), (128, 64, 64), (128, 65, 128),
                                      (192, 65, 128), (192, 128, 128), (192, 129, 192)):
            with self.subTest(width=width, live=live):
                a = np.zeros((width, 1, 1, 4))
                a[:live] = 1
                original = (a, np.ones(width), np.ones((8, 1, 1, width)), np.zeros(8))
                (w, b), (p, d) = prepare.compact_unit(*original)
                self.assertEqual((len(w), len(b), p.shape[-1]), (expected,) * 3)
                if width == expected:
                    for before, after in zip(original, (w, b, p, d), strict=True):
                        np.testing.assert_array_equal(before, after)

    def test_folded_packed_network_matches_onnx_for_multiple_pixels(self):
        raw = unit()
        original = onnx.load_model_from_string(raw)
        onnx.checker.check_model(original, full_check=True)
        pixels = np.arange(48, dtype=np.float32).reshape(1, 3, 4, 4) / 16 - 1.25
        expected, = ReferenceEvaluator(original).run(None, {"x": pixels})
        graph = prepare.Lower(raw).lower()
        expand, project = graph.steps
        self.assertEqual((expand.channels, expand.activation, project.x), (64, "gelu", 1))
        w, b = unpack(graph, expand, 4)
        p, d = unpack(graph, project, 64)
        # Exactly representable weights isolate the rewrite from GPU rounding.
        x = pixels.transpose(0, 2, 3, 1).astype(np.float64)
        u = x @ w[:, :3].T + b
        gelu = .5 * u * np.vectorize(math.erfc)(-u / math.sqrt(2))
        actual = (gelu @ p.T + d).transpose(0, 3, 1, 2)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-7)

    def test_shared_aliases_residuals_and_spatial_projections_are_not_pruned(self):
        for options in (dict(share="branch"), dict(share="skip"), dict(spatial=True)):
            with self.subTest(**options):
                raw = unit(**options)
                onnx.checker.check_model(onnx.load_model_from_string(raw), full_check=True)
                graph = prepare.Lower(raw).lower()
                expanded, projected = graph.steps[:2]
                self.assertEqual(expanded.channels, 128)
                self.assertEqual(projected.x, 1)
                rows, bias = unpack(graph, expanded, 4)
                np.testing.assert_array_equal(rows[:, :3], graph.constants["w"][:, :, 0, 0])
                np.testing.assert_array_equal(bias, graph.constants["bias"])
                if options.get("share") == "skip":
                    self.assertEqual(projected.y, projected.x)
                if options.get("share") == "branch":
                    self.assertEqual(graph.steps[2].x, projected.x)

    def test_expansion_with_skip_or_other_consumers_keeps_full_width(self):
        for extra in ("skip", "y", "z", "t"):
            with self.subTest(extra=extra):
                graph = prepare.Lower(unit())
                graph.steps = [prepare.Instruction("conv", 0, 128),
                               prepare.Instruction("conv", 1, 128, activation="gelu", y=int(extra == "skip")),
                               prepare.Instruction("conv", 2, 8)]
                if extra != "skip":
                    graph.steps.append(prepare.Instruction("pyramid", 3, 32, **{extra: 2}))
                graph.layers = {1: (np.zeros((128, 1, 1, 128)), np.zeros(128)),
                                2: (np.ones((8, 1, 1, 128)), np.zeros(8))}
                graph.layers[1][0][0] = 1
                graph.pack_layers()
                self.assertEqual(graph.steps[1].channels, 128)


class GraphGuards(unittest.TestCase):
    def test_nonfinite_and_external_initializers_are_refused_before_lowering(self):
        graph = onnx.load_model_from_string(unit())
        weight = graph.graph.initializer[0]
        values = numpy_helper.to_array(weight).copy()
        values[126] = np.inf  # This row has no projection and would otherwise be pruned.
        weight.CopyFrom(numpy_helper.from_array(values, "w"))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            prepare.Lower(graph.SerializeToString())
        weight.ClearField("raw_data")
        weight.data_location = onnx.TensorProto.EXTERNAL
        weight.external_data.add(key="location", value="external.bin")
        with patch.object(numpy_helper, "to_array") as load, self.assertRaisesRegex(ValueError, "external"):
            prepare.Lower(graph.SerializeToString())
        load.assert_not_called()

    def test_gelu_requires_exact_constants_and_wiring(self):
        for name in ("sqrt2", "one", "half"):
            graph = prepare.Lower(unit())
            graph.constants[name] = np.nextafter(graph.constants[name], np.float32(3.))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "GELU constant"):
                graph.lower()
        for i in range(1, 6):
            graph = prepare.Lower(unit())
            graph.nodes[i].args[0] = "x"
            with self.subTest(node=i), self.assertRaisesRegex(ValueError, "GELU wiring"):
                graph.lower()

    def test_spatial_padding_stride_and_depthwise_channels_match_kernels(self):
        for attrs, reason in ((dict(strides=[1, 2]), "pointwise stride"), (dict(pads=[1]*4), "padding"),
                              (dict(dilations=[2, 1]), "spatial kernel"), (dict(strides=[0, 1]), "spatial kernel")):
            raw = model([node("Conv", "out", "x", "w", **attrs)], dict(w=np.zeros((8, 3, 1, 1))))
            with self.subTest(attrs=attrs), self.assertRaisesRegex(ValueError, reason):
                prepare.Lower(raw).lower()
        for channels, reason in ((3, "input channels"), (8, "depthwise padding")):
            nodes = [node("Conv", "features", "x", "w"), node("Conv", "out", "features", "v", group=channels)]
            if channels == 3:
                nodes = [node("Conv", "out", "x", "v", group=channels)]
            raw = model(nodes, dict(w=np.ones((8, 3, 1, 1)), v=np.ones((channels, 1, 2, 2))))
            with self.subTest(channels=channels), self.assertRaisesRegex(ValueError, reason):
                prepare.Lower(raw).lower()

    def test_pooled_concatenation_needs_two_equal_half8_branches(self):
        for c, other in ((8, 8), (6, 6), (8, 16)):
            nodes = [node("Conv", "a", "x", "w"), node("Conv", "b", "x", "v"),
                     node("MaxPool", "pool", "a", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
                     node("Concat", "out", "pool", "b", axis=1)]
            raw = model(nodes, dict(w=np.ones((c, 3, 1, 1)), v=np.ones((other, 3, 1, 1))))
            if c == other == 8:
                self.assertEqual(prepare.Lower(raw).lower().steps[-1].channels, 16)
            else:
                with self.subTest(c=c, other=other), self.assertRaisesRegex(ValueError, "max pool channels"):
                    prepare.Lower(raw).lower()

    def test_stem_join_stores_pooled_map_before_branch_without_modifying_weights(self):
        weights = dict(w=np.ones((64, 3, 1, 1)), h=np.ones((32, 64, 1, 1)),
                       v=np.ones((64, 32, 2, 2)))
        branch = [node("Conv", "a", "x", "w"), node("Conv", "h1", "a", "h"),
                  node("Conv", "b", "h1", "v", auto_pad="SAME_UPPER"), node("Relu", "r", "b")]
        original = prepare.Lower(model(branch, weights)).lower()
        nodes = branch + [node("MaxPool", "pool", "a", kernel_shape=[2, 2], auto_pad="SAME_UPPER"),
                          node("Concat", "out", "pool", "r", axis=1)]
        merged = prepare.Lower(model(nodes, weights)).lower()
        self.assertEqual([s.op for s in merged.steps], ["conv", "conv", "stem_join"])
        join = merged.steps[-1]
        self.assertEqual((join.x, join.y, join.channels), (2, 1, 128))
        self.assertEqual(merged.blob, original.blob)

    def test_pyramid_uses_nearest_floor_and_exact_level_order(self):
        nodes = []
        for level in range(4):
            nodes.append(node("Conv", f"x{level}", "x" if level == 0 else f"x{level-1}",
                              "first" if level == 0 else "conv", pads=[1]*4, strides=[2, 2]))
        constants = dict(first=np.ones((8, 3, 3, 3)), conv=np.ones((8, 8, 3, 3)), roi=[])
        for level in (3, 2, 1):
            constants[f"factor{level}"] = [1, 1, 2**level, 2**level]
            nodes.append(node("Resize", f"up{level}", f"x{level}", "roi", f"factor{level}", mode="nearest",
                              coordinate_transformation_mode="asymmetric", nearest_mode="floor"))
        nodes.append(node("Concat", "pyramid", "up3", "up2", "up1", "x0", axis=1))
        raw = model(nodes, constants, shape=(1, 3, 32, 32), result=(1, 32, 16, 16))
        step = prepare.Lower(raw).lower().steps[-1]
        self.assertEqual((step.op, step.channels, step.x, step.y, step.z, step.t), ("pyramid", 32, 4, 3, 2, 1))
        for field in ("mode", "nearest_mode", "coordinate_transformation_mode", "scale", "concat"):
            graph = prepare.Lower(raw)
            if field == "scale":
                graph.constants["factor2"] = np.array([1, 1, 2, 2])
            elif field == "concat":
                graph.nodes[-1].args[:2] = ["up2", "up3"]
            else:
                graph.nodes[-2].attrs[field] = b"other"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "pyramid"):
                graph.lower()

    def test_scale_and_mean_vector_widths_and_spatial_axes(self):
        for channels, op, error in ((6, node("Mul", "out", "a", "a"), "scale channels"),
                                    (12, node("GlobalAveragePool", "out", "a"), "channel average"),
                                    (16, node("ReduceMean", "out", "a", axes=[1, 2]), "channel average"),
                                    (16, node("ReduceMean", "out", "a", axes=[2, 3], keepdims=0), "channel average")):
            raw = model([node("Conv", "a", "x", "w"), op], dict(w=np.ones((channels, 3, 1, 1))))
            with self.subTest(channels=channels, op=op.op_type), self.assertRaisesRegex(ValueError, error):
                prepare.Lower(raw).lower()

    def test_recognition_padding_restore_requires_width_quarter_and_height_three(self):
        prepare.Lower(recognizer(1, gated=True)).lower().validate_recipe(False)
        for strides, message in (((16, 2), "channel average width"), ((8, 4), "pool shape"),
                                 ((5, 4), "spatial stride")):
            graph = prepare.Lower(recognizer(1, gated=True, strides=strides)).lower()
            with self.subTest(strides=strides), self.assertRaisesRegex(ValueError, message):
                graph.validate_recipe(False)
        graph = prepare.Lower(recognizer(1))
        graph.nodes[-1].attrs["axis"] = 1
        with self.assertRaisesRegex(ValueError, "classifier Softmax"):
            graph.lower()

    def test_tiny_sequence_convolution_keeps_the_channel_axis_and_hard_swish(self):
        def graph(axis=2, squeeze=2, perm=(0, 2, 1)):
            nodes = [node("Conv", "stem", "x", "w", strides=[16, 4], pads=[1]*4),
                     node("AveragePool", "pooled", "stem", kernel_shape=[3, 2], strides=[3, 2]),
                     node("Squeeze", "flat", "pooled", axes=[2]),
                     node("Transpose", "seq", "flat", perm=[0, 2, 1]),
                     node("Transpose", "channels", "seq", perm=perm),
                     node("Unsqueeze", "spatial", "channels", axes=[axis]),
                     node("Conv", "temporal", "spatial", "t", pads=[0, 1, 0, 1]),
                     node("Squeeze", "reduced", "temporal", axes=[squeeze]),
                     node("BatchNormalization", "norm", "reduced", "one", "zero", "zero", "one", epsilon=.001),
                     node("HardSigmoid", "gate", "norm", alpha=1/6, beta=.5),
                     node("Mul", "product", "gate", "norm"),
                     node("Transpose", "out", "product", perm=[0, 2, 1]),
                     node("MatMul", "logits", "out", "classifier"),
                     node("Softmax", "prob", "logits", axis=2)]
            return model(nodes, dict(w=np.ones((8,3,3,3)), t=np.ones((8,8,1,3)), one=np.ones(8),
                                     zero=np.zeros(8), classifier=np.ones((8,6906))),
                         shape=(1,3,48,16), result=(1,2,6906))
        lowered = prepare.Lower(graph()).lower()
        lowered.validate_recipe(False)
        self.assertEqual(lowered.steps[-2].activation, "hard_swish")
        self.assertEqual(lowered.steps[-1].channels, 6906)
        for invalid in (graph(axis=1), graph(squeeze=3), graph(perm=(0,1,2))):
            with self.assertRaisesRegex(ValueError, "sequence"):
                prepare.Lower(invalid).lower()

    def test_sequence_layout_and_pool_cannot_be_bypassed(self):
        graph = prepare.Lower(recognizer(1))
        graph.nodes[3].attrs["perm"] = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, "sequence permutation"):
            graph.lower()
        graph = prepare.Lower(recognizer(1))
        graph.constants["axes"] = np.array([3])
        with self.assertRaisesRegex(ValueError, "sequence squeeze"):
            graph.lower()
        graph = prepare.Lower(recognizer(1)).lower()
        graph.steps[-1].x = 1
        with self.assertRaisesRegex(ValueError, "pool bypass"):
            graph.validate_recipe(False)
        graph.steps.pop(1)
        graph.steps[0].stride_x, graph.steps[0].stride_y = 8, 48
        with self.assertRaisesRegex(ValueError, "missing recognition pool"):
            graph.validate_recipe(False)

    def test_detector_output_must_match_vectorized_sigmoid_and_full_resolution(self):
        for channels in (2, 6):
            with self.subTest(channels=channels), self.assertRaisesRegex(ValueError, "detector output"):
                prepare.Lower(detector(1, channels)).lower().validate_recipe(True)
        graph = prepare.Lower(detector(1))
        graph.nodes[-1].op = "Relu"
        with self.assertRaisesRegex(ValueError, "detector output"):
            graph.lower().validate_recipe(True)
        graph = prepare.Lower(detector(1))
        graph.nodes[0].attrs["strides"] = [2, 1]
        with self.assertRaisesRegex(ValueError, "output shape"):
            graph.lower().validate_recipe(True)

    def test_projection_means_follow_the_affine_table(self):
        rng = np.random.default_rng(8)
        means = (np.arange(128) / 16 - 3).astype("<f2")
        lowered = prepare.Lower(detector(1), means)
        filters = [rng.normal(size=(outputs, 1, 1, inputs)) for outputs, inputs in ((128, 4), (256, 128), (8, 256))]
        for x, weights in enumerate(filters):
            lowered.steps.append(prepare.Instruction("conv", x, len(weights)))
            lowered.weights(lowered.steps[-1], weights, np.zeros(len(weights)))
        wide = lowered.steps[1]
        end = wide.affine + 256 * 8
        self.assertEqual(lowered.blob[end:end + 256], means.tobytes())
        self.assertEqual(len(lowered.means), 0)
        # The neighbouring narrow layers take no means of their own.
        self.assertLess(lowered.steps[2].weights - (end + 256), 256)
        for bad in (means[:-1], np.full(128, np.nan, "<f2")):
            short = prepare.Lower(detector(1), bad)
            short.steps = lowered.steps[:1]
            with self.assertRaisesRegex(ValueError, "projection means"):
                short.weights(prepare.Instruction("conv", 1, 256), filters[1], np.zeros(256))

    def test_projection_predicate_matches_the_device(self):
        source = (Path(prepare.__file__).parents[2] / "src/amd/kernel_abi.hpp").read_text(encoding="utf-8")
        self.assertIn("p.c >= 128 && p.c <= 2048 && p.c%32 == 0 && p.oc >= 128 && p.oc <= 2048 && p.oc%128 == 0", source)
        for inputs, outputs, expected in ((128, 128, True), (160, 256, True), (2048, 2048, True), (96, 128, False),
                                          (144, 128, False), (128, 192, False), (2080, 128, False), (128, 2176, False)):
            self.assertEqual(prepare.byte_projection(prepare.Instruction("conv", 1, outputs), inputs), expected)
        for change in (dict(height=3), dict(width=3), dict(stride_y=2), dict(stride_x=2)):
            self.assertFalse(prepare.byte_projection(prepare.Instruction("conv", 1, 128, **change), 128))
        self.assertFalse(prepare.byte_projection(prepare.Instruction("depthwise", 1, 128), 128))

    def test_checked_in_means_belong_to_the_pinned_models(self):
        pins = prepare.pinned((prepare.ROOT / prepare.MANIFEST).read_bytes())
        for task, name in prepare.MEANS.items():
            raw = (prepare.ROOT / name).read_bytes()
            self.assertEqual(raw[:32].hex(), pins[task][1])
            values = np.frombuffer(raw, "<f2", offset=32)
            self.assertTrue(len(values) and np.isfinite(values).all() and np.abs(values).max() < 64)

    def test_rejects_bad_interface_domain_or_arity(self):
        graph = onnx.load_model_from_string(detector(1))
        graph.graph.input.add().CopyFrom(graph.graph.input[0])
        with self.assertRaisesRegex(ValueError, "interface"):
            prepare.Lower(graph.SerializeToString())
        for op in (node("Relu", "out", "x", domain="foreign"),
                   helper.make_node("Split", ["x"], ["a", "b"])):
            with self.assertRaisesRegex(ValueError, "domain or arity"):
                prepare.Lower(model([op], {}))

    def test_rejects_unsupported_channels_spatial_and_sequence_shapes(self):
        tests = [
            ("channel count", node("Conv", "out", "x", "w"), dict(w=np.zeros((8, 4, 1, 1)))),
            ("channel count", node("Conv", "out", "x", "w", group=3), dict(w=np.zeros((6, 1, 3, 3)))),
            ("upsample", node("ConvTranspose", "out", "x", "w", strides=[1, 2]), dict(w=np.zeros((3, 1, 2, 2)))),
            ("upsample", node("ConvTranspose", "out", "x", "w", strides=[2, 2]), dict(w=np.zeros((3, 1, 3, 3)))),
            ("recognition pool", node("AveragePool", "out", "x", kernel_shape=[3, 2], strides=[3, 1]), {}),
            ("channel average", node("GlobalAveragePool", "out", "x"), {}),
            ("QKV", node("Reshape", "out", "x", "axes"), dict(axes=[0, -1, 3, 8, 1])),
            ("QKV", node("Reshape", "out", "x", "axes"), dict(axes=[0, -1, 3, 8])),
            ("Unconsumed", node("Unknown", "out", "x"), {}),
        ]
        for error, op, constants in tests:
            with self.subTest(op=op.op_type, error=error), self.assertRaisesRegex(ValueError, error):
                prepare.Lower(model([op], constants)).lower()

    def test_classifier_requires_softmax_and_the_graph_must_end_at_its_output(self):
        graph = onnx.load_model_from_string(recognizer(1))
        del graph.graph.node[-1]
        graph.graph.output[0].name = "biased"
        with self.assertRaisesRegex(ValueError, "Softmax"):
            prepare.Lower(graph.SerializeToString()).lower()
        graph = onnx.load_model_from_string(detector(1))
        graph.graph.output[0].name = "features"
        with self.assertRaisesRegex(ValueError, "result"):
            prepare.Lower(graph.SerializeToString()).lower()


class Artifacts(unittest.TestCase):
    def setUp(self):
        work = Path(os.environ.get("OKUFLOW_WORK_DIR") or prepare.ROOT / ".work")
        work.mkdir(exist_ok=True, parents=True)
        scratch = tempfile.TemporaryDirectory(dir=work, prefix="amd-prepare-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.enterContext(patch.object(prepare, "ROOT", self.root))
        self.models = self.root / "input"
        self.output = self.root / "output"
        self.header = self.root / "headers" / "recipes.hpp"
        self.pins = {}
        for i, task in enumerate(prepare.MODELS, start=1):
            raw = detector(i) if task.startswith("det/") else recognizer(i)
            onnx.checker.check_model(onnx.load_model_from_string(raw), full_check=True)
            path = self.models / task / "inference.onnx"
            path.parent.mkdir(parents=True)
            path.write_bytes(raw)
            self.pin(task, raw)
        self.manifest = self.root / prepare.MANIFEST
        self.manifest.parent.mkdir(parents=True)
        self.write_pins()

    def write_pins(self):
        entries = [dict(kind=task.split("/")[0], tier=task.split("/")[1], directory=task,
                        files={"inference.onnx": digest}) for task, digest in self.pins.items()]
        self.manifest.write_text(json.dumps(dict(models=entries)), encoding="utf-8")

    def pin(self, task, raw):
        digest = hashlib.sha256(raw)
        self.pins[task] = digest.hexdigest()
        if task in prepare.MEANS:  # The generated graphs have no wide projections.
            calibration = self.root / prepare.MEANS[task]
            calibration.parent.mkdir(parents=True, exist_ok=True)
            calibration.write_bytes(digest.digest())

    def generate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.prepare(self.models, self.output, self.header)

    def previous_outputs(self):
        self.output.mkdir()
        self.header.parent.mkdir()
        for name in prepare.MODELS.values():
            (self.output / f"{name}.bin").write_bytes(f"previous {name}".encode("ascii"))
        self.header.write_bytes(b"previous header")

    def files(self):
        return {p.relative_to(self.root): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.root.rglob("*") if p.is_file()}

    def assert_preserved(self, before):
        self.assertEqual(self.files(), before)
        self.assertFalse(list(self.root.rglob("amd-prepare-*")))

    def test_install_verifies_compiled_recipe_before_replacing_any_weights(self):
        self.generate()
        checked = self.root / "src/amd/recipes.hpp"
        checked.parent.mkdir(parents=True)
        valid = self.header.read_text(encoding="ascii")
        checked.write_text(valid + "stale", encoding="ascii")
        weight = self.output / "det_small.bin"
        expected = weight.read_bytes()
        weight.write_bytes(b"previous")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "compiled AMD recipes"):
                prepare.prepare(self.models, self.output)
            self.assertEqual(weight.read_bytes(), b"previous")
            checked.write_bytes(valid.replace("\n", "\r\n").encode("ascii"))
            prepare.prepare(self.models, self.output)
        self.assertEqual(weight.read_bytes(), expected)
        self.assertEqual(checked.read_bytes(), valid.replace("\n", "\r\n").encode("ascii"))

    def test_deterministic_recipes_bind_all_source_and_packed_digests(self):
        self.assertEqual(prepare.MODELS, {"det/medium": "det", "det/tiny": "det_tiny",
                                         "rec/medium": "rec", "rec/small": "rec_small",
                                         "det/small": "det_small", "rec/tiny": "rec_tiny"})
        self.generate()
        header = self.header.read_text(encoding="ascii")
        self.assertNotIn(str(self.root), header)
        self.assertEqual(header.count("inline constexpr Step "), 6)
        for task, name in prepare.MODELS.items():
            raw = (self.output / f"{name}.bin").read_bytes()
            packed = hashlib.sha256(raw).hexdigest()
            source = self.pins[task]
            detector_flag = "true" if task.startswith("det/") else "false"
            calibrated = "true" if task == "rec/medium" else "false"
            self.assertIn(f'{{"{name}", "{source}", "{packed}", {len(raw)}, {detector_flag}, {calibrated}, {name}_steps}}', header)
        first = {path: path.read_bytes() for path in [self.header, *self.output.iterdir()]}
        with patch.object(Path, "replace") as replace:
            self.generate()
            replace.assert_not_called()
        self.assertEqual(first, {path: path.read_bytes() for path in [self.header, *self.output.iterdir()]})
        self.assertEqual(len(first), 7)
        self.assertFalse(list(self.root.rglob("*.tmp")))

    def test_truncation_and_same_length_tampering_rejected_before_parsing(self):
        first = self.models / next(iter(prepare.MODELS)) / "inference.onnx"
        raw = first.read_bytes()
        for kind, contents in (("size", raw[:-1]), ("digest", raw[:-1] + bytes([raw[-1] ^ 1]))):
            first.write_bytes(contents)
            with self.subTest(kind=kind), patch.object(prepare, "Lower") as lower:
                with self.assertRaisesRegex(ValueError, "digest"):
                    self.generate()
                lower.assert_not_called()
                self.assertFalse(self.header.exists())
                self.assertFalse(list(self.output.glob("*")))

    def test_late_tamper_or_invalid_pinned_graph_preserves_all_previous_outputs(self):
        self.previous_outputs()
        last = self.models / "rec/small/inference.onnx"
        last.write_bytes(last.read_bytes()[::-1])
        for reason in ("digest", "channel average width"):
            if reason != "digest":
                raw = recognizer(1, gated=True, strides=(16, 2))
                last.write_bytes(raw)
                self.pin("rec/small", raw)
                self.write_pins()
            before = self.files()
            with self.subTest(reason=reason), patch.object(Path, "replace") as replace:
                with self.assertRaisesRegex(ValueError, reason):
                    self.generate()
                replace.assert_not_called()
                self.assert_preserved(before)

    def test_calibration_must_match_the_source_graph_and_its_projections(self):
        self.generate()
        before = self.files()
        path = self.root / prepare.MEANS["rec/medium"]
        good = path.read_bytes()
        for contents, reason in ((good[:-1], "calibration"), (good[::-1], "calibration"),
                                 (good + b"\0", "calibration"), (good + b"\0\0", "unused projection means")):
            path.write_bytes(contents)
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                self.generate()
            path.write_bytes(good)
            self.assert_preserved(before)

    def test_existing_temporary_names_are_never_used(self):
        self.previous_outputs()
        unrelated = [p.with_suffix(".tmp") for p in [self.header, *self.output.iterdir()]]
        for path in unrelated:
            path.write_bytes(b"unrelated")
        self.generate()
        self.assertTrue(all(path.read_bytes() == b"unrelated" for path in unrelated))
        self.assertFalse(list(self.root.rglob("amd-prepare-*")))

    def test_source_manifest_and_generated_file_collisions_refused_before_conversion(self):
        self.previous_outputs()
        source = self.models / "det/medium/inference.onnx"
        before = self.files()
        for header in (source, self.manifest, self.output / "det.bin", self.output / ".." / "output" / "rec.bin"):
            with self.subTest(header=header), patch.object(prepare, "Lower") as lower:
                with self.assertRaisesRegex(ValueError, "collides"):
                    prepare.prepare(self.models, self.output, header)
                lower.assert_not_called()
                self.assert_preserved(before)

    def test_hard_linked_source_cannot_be_an_output(self):
        self.output.mkdir()
        target = self.output / "det.bin"
        target.hardlink_to(self.models / "det/medium/inference.onnx")
        before = self.files()
        with self.assertRaisesRegex(ValueError, "AMD output"):
            self.generate()
        self.assert_preserved(before)

    def test_redirected_destination_rejected_without_creating_files(self):
        target = self.root / "other"
        target.mkdir()
        try:
            self.output.symlink_to(target, target_is_directory=True)
        except OSError as error:
            self.skipTest(f"Directory links unavailable on this machine ({error})")
        with self.assertRaisesRegex(ValueError, "Redirected"):
            self.generate()
        self.assertFalse(list(target.iterdir()))

    def test_short_staging_write_preserves_all_previous_outputs(self):
        self.previous_outputs()
        before = self.files()
        write = Path.write_bytes

        def short_write(path, data):
            return write(path, data[:-1] if path.name == "2.new" else data)

        with patch.object(Path, "write_bytes", short_write), patch.object(Path, "replace") as replace:
            with self.assertRaisesRegex(OSError, "Incomplete write"):
                self.generate()
            replace.assert_not_called()
        self.assert_preserved(before)

    def test_manifest_change_during_lowering_and_bad_backup_preserve_previous_outputs(self):
        self.previous_outputs()
        before = self.files()
        original = self.manifest.read_bytes()
        lower = prepare.Lower.lower

        def changed(graph):
            self.manifest.write_bytes(original + b"\n")
            return lower(graph)

        with patch.object(prepare.Lower, "lower", changed), self.assertRaisesRegex(ValueError, "manifest changed"):
            self.generate()
        self.assertEqual(self.manifest.read_bytes(), original + b"\n")
        self.manifest.write_bytes(original)
        self.assert_preserved(before)

        def corrupt(source, backup):
            backup.write_bytes(source.read_bytes()[:-1])

        with patch.object(prepare.shutil, "copy2", corrupt), self.assertRaisesRegex(OSError, "Incomplete backup"):
            self.generate()
        self.assert_preserved(before)

    def test_locked_header_rolls_back_replacements_and_removes_new_outputs(self):
        self.previous_outputs()
        (self.output / "rec.bin").unlink()
        before = self.files()
        replace = Path.replace
        attempted = []

        def fail_header(staged, dest):
            attempted.append(dest)
            if dest == self.header:
                raise PermissionError("locked header")
            return replace(staged, dest)

        with patch.object(Path, "replace", fail_header), self.assertRaisesRegex(PermissionError, "locked header"):
            self.generate()
        self.assertEqual(attempted[:len(prepare.MODELS)+1], [*(self.output / f"{name}.bin" for name in prepare.MODELS.values()),
                                         self.header])
        self.assert_preserved(before)

    def test_failed_rollback_reports_and_retains_recoverable_copy(self):
        self.previous_outputs()
        replace = Path.replace
        failed = self.output / "det.bin"

        def fail_twice(staged, dest):
            if dest == self.header or (dest == failed and staged.suffix == ".old"):
                raise PermissionError("denied")
            return replace(staged, dest)

        with patch.object(Path, "replace", fail_twice), self.assertRaisesRegex(RuntimeError, "rollback failed") as raised:
            self.generate()
        recovery, = self.output.rglob("*.old")
        self.assertEqual(recovery.read_bytes(), b"previous det")
        self.assertIn(str(recovery), str(raised.exception))
        self.assertEqual(self.header.read_bytes(), b"previous header")
        for name in ("rec", "rec_small", "det_tiny"):
            self.assertEqual((self.output / f"{name}.bin").read_bytes(), f"previous {name}".encode("ascii"))


if __name__ == "__main__":
    unittest.main()
