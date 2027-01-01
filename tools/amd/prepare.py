"""Lower the six verified PP-OCRv6 graphs for the native AMD (HIP) text path.

This is a build tool. The application does not parse ONNX for this path or
compile user data. Only the exact graphs in scripts/uct/pins.json are accepted. The generated
header binds the instruction stream and external packed weights to one binary.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import stat
import tempfile

import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[2]
MODELS = {"det/medium": "det", "rec/medium": "rec", "det/tiny": "det_tiny", "rec/small": "rec_small",
          "det/small": "det_small", "rec/tiny": "rec_tiny"}
MANIFEST = "scripts/uct/pins.json"
# RDNA 2 runs the wide projections of these models with 8-bit weights. Each
# file holds the source SHA-256, then half values. See calibrate.py.
MEANS = {"rec/medium": "tools/amd/rec_means.bin"}


def pinned(manifest):
    """Folder and SHA-256 of each source graph, from the shared model pins."""
    found = {f"{m['kind']}/{m['tier']}": (m["directory"], m["files"]["inference.onnx"])
             for m in json.loads(manifest)["models"]}
    return {task: found[task] for task in MODELS}


def require(value, detail):
    if not value:
        raise ValueError(f"Unexpected OCR graph: {detail}")


def compact_unit(expand, bias, project, offset):
    """Remove exact zero paths in a 1x1 -> GELU -> 1x1 unit, in source precision."""
    require(expand.ndim == project.ndim == 4 and expand.shape[1:3] == project.shape[1:3] == (1, 1)
            and bias.shape == (expand.shape[0],) == (project.shape[3],)
            and offset.shape == (project.shape[0],), "pointwise unit shape")
    require(all(np.isfinite(v).all() for v in (expand, bias, project, offset)), "nonfinite unit weight")
    dynamic = np.any(expand != 0, axis=(1, 2, 3))
    used = np.any(project != 0, axis=(0, 1, 2))
    keep = np.flatnonzero(dynamic & used)
    # Whole 64-channel tiles keep this on the dense kernel. Do not perturb
    # the rounding of a layer if eliminating work cannot save a tile.
    size = (len(keep) + 63) // 64 * 64
    if not size or size >= len(bias):
        return (expand, bias), (project, offset)
    # An all-zero expand row still contributes GELU(bias) at every pixel.
    # Its only consumer is pointwise, so there is no border correction.
    offset = offset.copy()
    for i in np.flatnonzero(used & ~dynamic):
        constant = bias[i] * .5 * (1 + math.erf(bias[i] / math.sqrt(2)))
        offset += project[:, 0, 0, i] * constant
    pad = size - len(keep)
    a = np.pad(expand[keep], ((0, pad), (0, 0), (0, 0), (0, 0)))
    b = np.pad(bias[keep], (0, pad))
    c = np.pad(project[:, :, :, keep], ((0, 0), (0, 0), (0, 0), (0, pad)))
    return (a, b), (c, offset)


def byte_projection(step, inputs):
    """Match byte_projection() in src/amd/kernel_abi.hpp."""
    return (step.op == "conv" and step.height == step.width == step.stride_y == step.stride_x == 1
            and 128 <= inputs <= 2048 and inputs % 32 == 0
            and 128 <= step.channels <= 2048 and step.channels % 128 == 0)


@dataclass
class Instruction:
    op: str
    x: int
    channels: int
    y: int = 0
    z: int = 0
    t: int = 0
    height: int = 1
    width: int = 1
    stride_y: int = 1
    stride_x: int = 1
    activation: str = "none"
    weights: int = 0
    affine: int = 0
    parameter: float = 0.0

    def cpp(self):
        return (f"    {{Op::{self.op}, {self.x}, {self.y}, {self.z}, {self.t}, {self.channels}, "
                f"{self.height}, {self.width}, {self.stride_y}, {self.stride_x}, "
                f"Activation::{self.activation}, {self.weights}, {self.affine}, {float(self.parameter).hex()}f}},")


@dataclass
class Node:
    op: str
    args: list[str]
    out: str
    attrs: dict


def load_graph(raw):
    m = onnx.load_model_from_string(raw)
    g = m.graph
    require(len(g.input) == len(g.output) == 1, "model interface")
    image, result = g.input[0].type.tensor_type, g.output[0].type.tensor_type
    require(image.elem_type == result.elem_type == onnx.TensorProto.FLOAT
            and len(image.shape.dim) == 4 and image.shape.dim[1].dim_value == 3, "model interface")
    weights = {}
    for i in g.initializer:
        require(i.name not in weights and not i.external_data and i.data_location != onnx.TensorProto.EXTERNAL,
                "duplicate or external weight")
        value = onnx.numpy_helper.to_array(i)
        require(value.dtype.kind in "fiu" and np.isfinite(value).all(), "nonfinite or invalid weight")
        weights[i.name] = value
    alias = {}
    nodes = []
    for n in g.node:
        require(not n.domain and len(n.output) == 1, "operator domain or arity")
        args = [alias.get(name, name) for name in n.input]
        if n.op_type == "Identity":
            require(len(args) == 1, "identity arity")
            alias[n.output[0]] = args[0]
            continue
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}
        nodes.append(Node(n.op_type, args, n.output[0], attrs))
    shapes = tuple(tuple(d.dim_value for d in t.shape.dim) for t in (image, result))
    return nodes, weights, g.input[0].name, alias.get(g.output[0].name, g.output[0].name), shapes


def spatial_attrs(node, h, w):
    """Check the padding convention used by the spatial and pooling kernels."""
    a = node.attrs
    sy, sx = a.get("strides", [1, 1])
    require(sy > 0 and sx > 0 and a.get("kernel_shape", [h, w]) == [h, w]
            and a.get("dilations", [1, 1]) == [1, 1], "spatial kernel")
    pads = [(h-1)//2, (w-1)//2, h//2, w//2]
    auto = a.get("auto_pad", b"NOTSET")
    require((auto == b"NOTSET" and a.get("pads", [0]*4) == pads)
            or (auto == b"SAME_UPPER" and sy == sx == 1 and "pads" not in a), "spatial padding")
    require(h != 1 or w != 1 or sy == sx == 1, "pointwise stride")
    return sy, sx


class Lower:
    def __init__(self, raw, means=None):
        self.means = means
        self.nodes, self.constants, image, self.output, self.shapes = load_graph(raw)
        self.slots = {image: 0}
        self.steps = []
        self.blob = bytearray()
        self.layers = {}
        self.at = 0

    def ch(self, x):
        return self.steps[x - 1].channels if x else 3

    def data(self, a, dtype="<f4"):
        self.blob.extend(bytes(-len(self.blob) % 256))
        offset = len(self.blob)
        a = np.asarray(a, dtype=dtype, order="C")
        require(np.isfinite(a).all(), "unrepresentable model weight")
        self.blob.extend(a.tobytes())
        return offset

    def is_next(self, *ops):
        return [n.op for n in self.nodes[self.at:self.at + len(ops)]] == list(ops)

    def take(self, op):
        require(self.is_next(op), f"expected {op} at {self.at}")
        self.at += 1
        return self.nodes[self.at - 1]

    def emit(self, step):
        require(math.isfinite(step.parameter), "nonfinite activation parameter")
        self.steps.append(step)
        self.slots[self.nodes[self.at - 1].out] = len(self.steps)

    def weights(self, step, matrix, bias):
        # Each row gets an exact power-of-two scale. Tiny weights are common
        # in the Medium graphs. Keep their significant bits across RDNA modes
        # and restore the row scale before applying the FP32 bias.
        count = step.channels * (4 if step.op == "transpose" else 1)
        if step.op == "stem_join":
            count //= 2  # The max-pooled half has no weights.
        require(count > 0 and bias.shape == (count,) and matrix.size > 0
                and matrix.shape[0] == count, "weight shape")
        rows = matrix.reshape(count, -1)
        high = np.abs(rows).max(axis=1)
        shift = np.where(high > 0, np.frexp(high)[1] - 1, 0).clip(-100, 100)
        restore = np.ldexp(np.ones(len(high)), shift)
        rows = rows / restore[:, None]
        if step.op == "depthwise":
            packed = rows.T
        else:
            # Adjacent pairs along K make one packed dot product, with
            # neighbouring output channels contiguous in GPU memory.
            require(rows.shape[1] % 2 == 0, "input channels")
            packed = rows.reshape(len(high), -1, 2).transpose(1, 0, 2)
        step.weights = self.data(packed, "<f2")
        step.affine = self.data(np.column_stack((restore, bias)))
        if self.means is not None and byte_projection(step, self.ch(step.x)):
            inputs = self.ch(step.x)
            # Typical inputs, contiguous with the affine table. The worker
            # uses them to center the error of rounding these weights.
            values, self.means = self.means[:inputs], self.means[inputs:]
            require(values.shape == (inputs,) and np.isfinite(values).all(), "projection means")
            self.blob.extend(values.astype("<f2").tobytes())

    def gelu(self, source):
        div, erf, add, mul, half = (self.take(op) for op in ("Div", "Erf", "Add", "Mul", "Mul"))
        require(div.args[:1] == [source] and erf.args == [div.out] and add.args[:1] == [erf.out]
                and mul.args in ([source, add.out], [add.out, source]) and half.args[:1] == [mul.out],
                "GELU wiring")
        for n, expected in ((div, np.float32(math.sqrt(2))), (add, 1.), (half, .5)):
            value = self.constants.get(n.args[-1])
            require(len(n.args) == 2 and value is not None and value.size == 1 and value.item() == expected,
                    "GELU constant")

    def conv(self):
        n = self.take(self.nodes[self.at].op)
        require(len(n.args) in (2, 3) and n.args[1] in self.constants, "convolution operands")
        x = self.slots[n.args[0]]
        w = self.constants[n.args[1]].astype(np.float64)
        if n.op == "MatMul":
            require(w.ndim == 2 and len(n.args) == 2, "projection shape")
            w = w.T[:, :, None, None]
        require(w.ndim == 4 and w.size > 0, "convolution weight shape")
        if n.op == "ConvTranspose":
            a = n.attrs
            require(w.shape[2:] == (2, 2) and a.get("kernel_shape", [2, 2]) == a.get("strides") == [2, 2]
                    and a.get("dilations", [1, 1]) == [1, 1] and a.get("pads", [0]*4) == [0]*4
                    and a.get("auto_pad", b"NOTSET") == b"NOTSET" and a.get("group", 1) == 1
                    and a.get("output_padding", [0, 0]) == [0, 0] and "output_shape" not in a, "upsample")
            w = w.transpose(1, 0, 2, 3)
        c, k, h, d = w.shape
        depth = n.attrs.get("group", 1) != 1
        require((k == 1 and c == self.ch(x) == n.attrs["group"]) if depth else k == self.ch(x),
                "channel count")
        # Only the initial spatial/RGB projection gets its missing fourth
        # channel padded. Subsequent projections read pairs from each pixel.
        require((depth or k % 2 == 0) if x else (n.op == "Conv" and not depth), "input channels")
        require(not depth or h % 2 == d % 2 == 1, "depthwise padding")
        sy, sx = (2, 2) if n.op == "ConvTranspose" else spatial_attrs(n, h, d)
        b = self.constants[n.args[2]].astype(np.float64) if len(n.args) == 3 else np.zeros(c)
        require(b.shape == (c,), "bias shape")
        if self.is_next("Add") and self.nodes[self.at].args[1] in self.constants:
            a = self.take("Add")
            detached = self.constants[a.args[1]]
            require(a.args[0] == n.out and detached.shape in ((1, c, 1, 1), (c,)), "bias")
            b = b + detached.reshape(-1)
        if self.is_next("Squeeze", "BatchNormalization"):
            squeeze = self.take("Squeeze")
            require(squeeze.args == [n.out] and squeeze.attrs.get("axes") == [2] and h == 1,
                    "sequence convolution squeeze")
        if self.is_next("BatchNormalization"):
            a = self.take("BatchNormalization")
            require(a.args[0] == self.nodes[self.at-2].out and len(a.args) == 5, "batch norm input")
            scale, offset, mean, var = (self.constants[j].astype(np.float64) for j in a.args[1:])
            require(scale.shape == offset.shape == mean.shape == var.shape == (c,)
                    and math.isfinite(a.attrs["epsilon"]) and np.all(var + a.attrs["epsilon"] > 0), "batch norm")
            scale /= np.sqrt(var + a.attrs["epsilon"])
            b = (b - mean) * scale + offset
            w *= scale[:, None, None, None]
        # One spatial convolution replaces all three linear branches of each
        # detector refinement. Count a shared bias once per use.
        if h == d and h in (3, 5, 7) and self.is_next("Conv", "Conv", "Add", "Add"):
            left, right = self.take("Conv"), self.take("Conv")
            for branch, axis in ((left, 3), (right, 2)):
                v = self.constants[branch.args[1]]
                sl = [slice(None)] * 4
                sl[axis] = slice(h // 2, h // 2 + 1)
                require(branch.args[0] == n.args[0] and v.shape == w[tuple(sl)].shape
                        and len(branch.args) == 3 and self.constants[branch.args[2]].shape == (c,)
                        and branch.attrs.get("group", 1) == n.attrs.get("group", 1)
                        and spatial_attrs(branch, *v.shape[2:]) == (sy, sx), "refinement")
                w[tuple(sl)] += v
                b += self.constants[branch.args[2]]
            pair = self.take("Add")
            total = self.take("Add")
            require(pair.args == [n.out, left.out] and total.args == [pair.out, right.out], "branch sum")
        op = "depthwise" if depth else "conv"
        if n.op == "ConvTranspose":
            op = "transpose"
        if n.op == "MatMul" and c in (18710, 6906):
            op = "classes"
            softmax = self.take("Softmax")
            require(softmax.args == [self.nodes[self.at-2].out] and softmax.attrs.get("axis") in (2, -1),
                    "classifier Softmax")
        step = Instruction(op, x, c, height=h, width=d, stride_y=sy, stride_x=sx)
        source = self.nodes[self.at-1].out
        if self.is_next("Relu"):
            require(self.take("Relu").args == [source], "ReLU wiring")
            step.activation = "relu"
        elif self.is_next("HardSigmoid"):
            hs = self.take("HardSigmoid")
            require(hs.args == [source] and hs.attrs["beta"] == 0.5, "gate offset")
            step.activation, step.parameter = "hard", hs.attrs["alpha"]
            if self.is_next("Mul") and self.nodes[self.at].args == [hs.out, source]:
                self.take("Mul")
                step.activation = "hard_swish"
        elif self.is_next("Div", "Erf", "Add", "Mul", "Mul"):
            self.gelu(source)
            step.activation = "gelu"
        elif self.is_next("Sigmoid"):
            sigmoid = self.take("Sigmoid")
            require(sigmoid.args == [source], "sigmoid wiring")
            if self.is_next("Mul"):
                require(self.take("Mul").args == [source, sigmoid.out], "SiLU wiring")
                step.activation = "silu"
            else:
                step.activation = "sigmoid"
        # A projected shortcut adds after activation, never before it.
        last = self.nodes[self.at - 1].out
        if self.is_next("Add") and self.nodes[self.at].args[1] == last:
            other = self.nodes[self.at].args[0]
            if self.slots.get(other) and self.ch(self.slots[other]) == c:
                step.y = self.slots[other]
                self.take("Add")
        if step.op == "transpose":
            # Spatial taps of a stride-two, non-overlapping transpose form
            # four ordinary projections, written in subpixel order.
            w = w.transpose(2, 3, 0, 1).reshape(4*c, k)
            b = np.tile(b, 4)
        elif not depth:
            w = w.transpose(0, 2, 3, 1)
            if not x:
                w = np.pad(w, ((0, 0), (0, 0), (0, 0), (0, 1)))
        self.layers[len(self.steps)] = (w, b)
        self.emit(step)

    def pack_layers(self):
        uses = Counter(j for s in self.steps for j in (s.x, s.y, s.z, s.t) if j)
        for i, (w, b) in self.layers.items():
            step = self.steps[i]
            if (step.op == "conv" and step.activation == "gelu" and not step.y
                    and step.height == step.width == 1 and uses[i+1] == 1 and i+1 in self.layers):
                nxt = self.steps[i+1]
                if nxt.op == "conv" and nxt.x == i+1 and nxt.height == nxt.width == 1:
                    (w, b), self.layers[i+1] = compact_unit(w, b, *self.layers[i+1])
                    step.channels = len(b)
            self.weights(step, w, b)
        self.layers.clear()
        require(self.means is None or not len(self.means), "unused projection means")

    def norm(self, x):
        mean = self.take("ReduceMean")
        self.take("Sub")
        exponent = self.constants[self.take("Pow").args[1]].item()
        variance = self.take("ReduceMean")
        require(exponent == 2 and all(n.attrs.get("axes") == [-1] and n.attrs.get("keepdims", 1) == 1
                                      for n in (mean, variance)), "layer norm reduction")
        epsilon = self.constants[self.take("Add").args[1]].item()
        self.take("Sqrt")
        self.take("Div")
        gamma = self.constants[self.take("Mul").args[1]]
        beta = self.constants[self.take("Add").args[1]]
        require(epsilon > 0 and gamma.shape == beta.shape == (self.ch(x),), "layer norm")
        self.emit(Instruction("norm", x, self.ch(x), affine=self.data(np.column_stack((gamma, beta))),
                              parameter=epsilon))

    def attention(self, x):
        shape = self.constants[self.take("Reshape").args[1]]
        require(shape.shape == (5,) and shape.dtype.kind in "iu" and list(shape[:4]) == [0, -1, 3, 8]
                and 0 < shape[4] <= 128 and shape[4] * 24 == self.ch(x), "QKV")
        require(self.take("Transpose").attrs.get("perm") == [2, 0, 3, 1, 4], "QKV permutation")
        self.take("Slice")
        self.take("Squeeze")
        multiplier = self.constants[self.take("Mul").args[1]].item()
        permutations = iter(([0, 1, 3, 2], [0, 2, 1, 3]))
        for op in ("Shape", "Reshape", "Slice", "Squeeze", "Slice", "Squeeze", "Transpose",
                   "MatMul", "Softmax", "MatMul", "Transpose", "Reshape"):
            node = self.take(op)
            if op == "Transpose":
                require(node.attrs.get("perm") == next(permutations), "attention permutation")
            if op == "Softmax":
                require(node.attrs.get("axis") in (3, -1), "attention Softmax")
        require(np.array_equal(self.constants.get(node.args[1]), [0, -1, self.ch(x) // 3]), "attention output")
        self.emit(Instruction("attention", x, self.ch(x) // 3, parameter=multiplier))

    def resize(self, factor):
        n = self.take("Resize")
        require(len(n.args) == 3 and n.attrs.get("mode") == b"nearest"
                and n.attrs.get("coordinate_transformation_mode") == b"asymmetric"
                and n.attrs.get("nearest_mode") == b"floor"
                and np.array_equal(self.constants.get(n.args[2]), [1, 1, factor, factor]), "pyramid resize")
        return n

    def lower(self):
        while self.at < len(self.nodes):
            n = self.nodes[self.at]
            if n.op in ("Conv", "MatMul", "ConvTranspose"):
                self.conv()
                continue
            # Tiny alternates NTC and NC1T for two temporal convolutions.
            # The device uses contiguous channels for both representations.
            if self.is_next("Transpose", "Unsqueeze") or self.is_next("Transpose", "MatMul"):
                require(n.args == [self.nodes[self.at-1].out] and n.attrs.get("perm") == [0, 2, 1],
                        "sequence transpose")
                self.slots[n.out] = self.slots[n.args[0]]
                self.take("Transpose")
                continue
            if self.is_next("Unsqueeze", "Conv", "Squeeze"):
                require(n.args == [self.nodes[self.at-1].out] and n.attrs.get("axes") == [2],
                        "sequence convolution axis")
                self.slots[n.out] = self.slots[n.args[0]]
                self.take("Unsqueeze")
                continue
            if n.op in ("Shape", "Unsqueeze", "Squeeze"):
                # Reshapes between NHWC [N,1,T,C] and sequences [N,T,C]
                # change no addresses. The pinned graph fixes the permutations.
                if n.op == "Shape":
                    ops = ("Shape", "Slice", "Squeeze", "Shape", "Slice", "Concat", "Reshape", "Transpose")
                elif n.op == "Unsqueeze":
                    ops = ("Unsqueeze", "Concat", "Reshape", "Transpose")
                else:
                    ops = ("Squeeze", "Transpose")
                previous = self.nodes[self.at - 1].out
                *_, reshape, transpose = (self.take(name) for name in ops)
                permutation = [0, 3, 1, 2] if n.op == "Unsqueeze" else [0, 2, 1]
                require(reshape.args[0] == previous and transpose.args == [reshape.out]
                        and transpose.attrs.get("perm") == permutation, "sequence permutation")
                if n.op == "Squeeze":
                    axes = self.constants.get(n.args[1]) if len(n.args) == 2 else n.attrs.get("axes")
                    require(np.array_equal(axes, [2]), "sequence squeeze")
                self.slots[transpose.out] = self.slots[previous]
                continue
            x = self.slots[n.args[0]]
            c = self.ch(x)
            if n.op == "MaxPool":
                self.take("MaxPool")
                concat = self.take("Concat")
                require(n.attrs.get("kernel_shape") == [2, 2] and spatial_attrs(n, 2, 2) == (1, 1)
                        and concat.attrs.get("axis") == 1 and len(concat.args) == 2
                        and concat.args[0] == n.out, "max pool concatenation")
                y = self.slots[concat.args[1]]
                require(c % 8 == 0 and self.ch(y) == c, "max pool channels")
                branch = self.steps[-1]
                if (c == 64 and y == len(self.steps) and x != y and branch.op == "conv" and not branch.y
                        and self.ch(branch.x) == 32 and branch.height == branch.width == 2
                        and branch.stride_x == branch.stride_y == 1 and branch.activation == "relu"):
                    # Store the two stem branches together as this 2x2
                    # convolution finishes. The unjoined result is private.
                    del self.slots[concat.args[1]]
                    branch.op, branch.y, branch.channels = "stem_join", x, 2*c
                    self.slots[concat.out] = y
                else:
                    self.emit(Instruction("max_concat", x, 2*c, y))
            elif n.op == "AveragePool":
                self.take("AveragePool")
                require(n.attrs.get("strides") == n.attrs.get("kernel_shape") == [3, 2]
                        and n.attrs.get("auto_pad", b"NOTSET") == b"NOTSET"
                        and n.attrs.get("pads", [0]*4) == [0]*4 and not n.attrs.get("ceil_mode")
                        and n.attrs.get("dilations", [1, 1]) == [1, 1], "recognition pool")
                self.emit(Instruction("pool", x, c))
            elif n.op == "ReduceMean" and n.attrs.get("axes") == [-1]:
                self.norm(x)
            elif n.op in ("ReduceMean", "GlobalAveragePool"):
                self.take(n.op)
                require(c % 8 == 0 and (n.op == "GlobalAveragePool" or
                        n.attrs.get("axes") == [2, 3] and n.attrs.get("keepdims", 1) == 1), "channel average")
                self.emit(Instruction("mean", x, c))
            elif n.op == "Mul":
                factor = self.slots[self.take("Mul").args[1]]
                require(c % 8 == 0 and self.ch(factor) == c, "scale channels")
                residual = self.is_next("Add") and self.nodes[self.at].args == [n.args[0], n.out]
                if residual:
                    self.take("Add")
                self.emit(Instruction("scale", x, c, factor, parameter=float(residual)))
            elif self.is_next("Resize", "Add"):
                self.resize(2)
                add = self.take("Add")
                y = self.slots[add.args[0]]
                require(add.args[1:] == [n.out] and c % 8 == 0 and self.ch(y) == c, "upsampled sum")
                self.emit(Instruction("up_add", x, c, y))
            elif self.is_next("Resize", "Resize", "Resize", "Concat"):
                resized = [self.resize(f) for f in (8, 4, 2)]
                concat = self.take("Concat")
                require(concat.attrs.get("axis") == 1 and len(concat.args) == 4
                        and concat.args[:3] == [level.out for level in resized], "pyramid concatenation")
                levels = [self.slots[level.args[0]] for level in resized] + [self.slots[concat.args[3]]]
                require(c % 8 == 0 and all(self.ch(slot) == c for slot in levels), "pyramid channels")
                self.emit(Instruction("pyramid", x, c * 4, *levels[1:]))
            elif n.op == "Reshape":
                self.attention(x)
            elif n.op == "Add":
                y = self.slots[self.take("Add").args[1]]
                require(y and self.ch(y) == c, "residual channels")
                self.emit(Instruction("add", x, c, y))
            else:
                raise ValueError(f"Unconsumed operation {n.op} at {self.at}")
        require(self.steps and self.slots.get(self.output) == len(self.steps), "result")
        # The fused detector head handles whole 16-channel panels. Zero
        # extend Small's final 24-channel convolution and both transposes.
        if len(self.steps) >= 3 and self.steps[-2].op == "transpose" and self.steps[-2].channels == 24:
            index = len(self.steps) - 3
            conv, up, end = self.steps[index:]
            require(conv.op == "conv" and conv.channels == 24 and not conv.y and up.x == index+1
                    and end.x == index+2 and end.op == "transpose" and end.channels == 1, "small head")
            w, b = self.layers[index]
            self.layers[index] = np.pad(w, ((0, 8), (0, 0), (0, 0), (0, 0))), np.pad(b, (0, 8))
            w, b = self.layers[index+1]
            self.layers[index+1] = (np.pad(w.reshape(4, 24, 24), ((0, 0), (0, 8), (0, 8))).reshape(128, 32),
                                    np.pad(b.reshape(4, 24), ((0, 0), (0, 8))).reshape(-1))
            w, b = self.layers[index+2]
            self.layers[index+2] = np.pad(w, ((0, 0), (0, 8))), b
            conv.channels = up.channels = 32
        self.pack_layers()
        return self

    def validate_recipe(self, detector):
        """Track one input tile. All legal images are exact multiples of this tile.

        (0, 0) denotes a global gate independent of the image dimensions. For
        recognition the mean and pool kernels restore padding at width / 4.
        """
        image, result = self.shapes
        last = self.steps[-1]
        if detector:
            require(len(result) == 4 and result[1] == 1 and last.op == "transpose" and last.channels == 1
                    and last.activation == "sigmoid" and self.ch(last.x) % 8 == 0 and not last.y, "detector output")
        else:
            require(image[2] == 48 and len(result) == 3 and result[2] == last.channels in (18710, 6906) and last.op == "classes"
                    and last.activation == "none" and not last.y, "recognition output")
        tile = (32, 32) if detector else (48, 8)
        sizes = [tile]
        pool_slot = 0
        for step in self.steps:
            # The restored sequence is wider than the cropped image. A skip
            # from before this boundary cannot share its storage layout.
            if pool_slot:
                require(step.x >= pool_slot and all(not i or i >= pool_slot for i in (step.y, step.z, step.t)),
                        "recognition pool bypass")
            h, w = sizes[step.x]
            out = h, w
            if step.op in ("conv", "depthwise"):
                require(h % step.stride_y == w % step.stride_x == 0, "spatial stride")
                out = h // step.stride_y, w // step.stride_x
            elif step.op in ("transpose", "up_add"):
                out = 2*h, 2*w
            elif step.op == "pyramid":
                require([sizes[i] for i in (step.y, step.z, step.t)] ==
                        [(h*k, w*k) for k in (2, 4, 8)], "pyramid shape")
                out = 8*h, 8*w
            elif step.op == "mean":
                require(h and (detector or w == tile[1] // 4), "channel average width")
                out = 0, 0
            elif step.op == "pool":
                require(not detector and not pool_slot and (h, w) == (3, 2), "recognition pool shape")
                pool_slot = len(sizes)
                out = 1, 1
            elif step.op in ("norm", "attention", "classes"):
                require(not detector and (h, w) == (1, 1) and (step.op != "classes" or step is last),
                        "sequence shape")
            if step.y and step.op != "pyramid":
                require(sizes[step.y] == ((0, 0) if step.op == "scale" else out), "branch shape")
            sizes.append(out)
        require(detector or pool_slot, "missing recognition pool")
        require(out == (tile if detector else (1, 1)), "output shape")


def check_paths(inputs, outputs):
    seen = {path.resolve() for path in inputs}
    for path in outputs:
        # Refuse redirected destinations, including Windows junctions and
        # hard links to inputs. Never create staging files through a link.
        for component in (*reversed(path.absolute().parents), path.absolute()):
            try:
                info = component.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError(f"Redirected AMD output path: {component}")
        resolved = path.resolve()
        if resolved in seen or any(resolved in p.parents or p in resolved.parents for p in seen):
            raise ValueError(f"AMD output collides with an input or output: {path}")
        if path.exists() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError(f"AMD output must be a regular file without other hard links: {path}")
        seen.add(resolved)


def write_outputs(files):
    """Stage and verify the complete set, then replace the header last."""
    directories = {}
    changes = []
    with ExitStack() as cleanup:
        for index, (dest, contents) in enumerate(files.items()):
            if dest.is_file() and dest.stat().st_size == len(contents) and dest.read_bytes() == contents:
                continue
            if dest.parent not in directories:
                dest.parent.mkdir(exist_ok=True, parents=True)
                work = Path(tempfile.mkdtemp(prefix="amd-prepare-", dir=dest.parent))
                directories[dest.parent] = work
                cleanup.callback(shutil.rmtree, work)
            work = directories[dest.parent]
            staged = work / f"{index}.new"
            if staged.write_bytes(contents) != len(contents) or staged.read_bytes() != contents:
                raise OSError(f"Incomplete write staging {dest}")
            backup = None
            if dest.exists():
                backup = work / f"{index}.old"
                shutil.copy2(dest, backup)
                if backup.read_bytes() != dest.read_bytes():
                    raise OSError(f"Incomplete backup of {dest}")
            changes.append((dest, staged, backup))

        done = []
        try:
            for dest, staged, backup in changes:
                staged.replace(dest)
                done.append((dest, backup))
        except BaseException:
            failures = []
            for dest, backup in reversed(done):
                try:
                    if backup is None:
                        dest.unlink(missing_ok=True)
                    else:
                        backup.replace(dest)
                except OSError as error:
                    failures.append(f"{dest} (backup {backup}): {error}")
            if failures:
                cleanup.pop_all()  # Leave recoverable copies in their private staging directories.
                paths = ", ".join(map(str, directories.values()))
                raise RuntimeError("AMD model rollback failed. " + ", ".join(failures) + f". Retained {paths}")
            raise


def prepare(models, output, header=None):
    manifest = ROOT / MANIFEST
    original = manifest.read_bytes()
    pins = pinned(original)
    sources = {task: models / pins[task][0] / "inference.onnx" for task in MODELS}
    targets = {task: output / (name + ".bin") for task, name in MODELS.items()}
    calibration = {task: ROOT / name for task, name in MEANS.items()}
    inputs = [manifest, *calibration.values(), Path(__file__), *sources.values()]
    if header is None:
        # Installing the pinned models never changes the source tree. Compare
        # all generated instructions and packed hashes before publishing files.
        checked = ROOT / "src/amd/recipes.hpp"
        inputs.append(checked)
        check_paths(inputs, targets.values())
    else:
        check_paths(inputs, [*targets.values(), header])
    measured = {task: path.read_bytes() for task, path in calibration.items()}
    files = {}
    code = ['// Generated by tools/amd/prepare.py from the pinned source graphs. Do not edit.',
            '#pragma once', '#include "model.hpp"', 'namespace okuflow::amd {']
    recipes = []
    for task, name in MODELS.items():
        path = f"{task}/inference.onnx"
        source = pins[task][1]
        raw = sources[task].read_bytes()
        if hashlib.sha256(raw).hexdigest() != source:
            raise ValueError(f"Wrong digest of {path}")
        means = None
        if task in measured:
            if measured[task][:32].hex() != source or len(measured[task]) % 2:
                raise ValueError(f"Wrong calibration of {path}. Run tools/amd/calibrate.py.")
            means = np.frombuffer(measured[task], "<f2", offset=32)
        graph = Lower(raw, means).lower()
        graph.validate_recipe(task.startswith("det/"))
        digest = hashlib.sha256(graph.blob).hexdigest()
        print(f"{task} {len(graph.steps)} operations, {len(graph.blob)} bytes, {digest}", flush=True)
        code.append(f"inline constexpr Step {name}_steps[] = {{")
        code.extend(s.cpp() for s in graph.steps)
        code.append("};")
        detector = "true" if task.startswith("det/") else "false"
        calibrated = "true" if task in MEANS else "false"
        recipes.append(f'    {{"{name}", "{source}", "{digest}", {len(graph.blob)}, {detector}, {calibrated}, {name}_steps}},')
        files[targets[task]] = graph.blob
    code += ["inline constexpr Recipe recipes[] = {", *recipes, "};", "} // namespace okuflow::amd", ""]
    recipe = "\n".join(code)
    if header is None:
        if checked.read_text(encoding="ascii") != recipe:
            raise ValueError("Packed models do not match the compiled AMD recipes")
    else:
        files[header] = recipe.encode("ascii")
    if manifest.read_bytes() != original or any(path.read_bytes() != measured[task] for task, path in calibration.items()):
        raise ValueError("AMD model manifest changed during conversion. Prepare the models again.")
    check_paths(inputs, files)
    write_outputs(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Destination, defaults to <models>/amd")
    parser.add_argument("--header", type=Path, help="Regenerate a recipe header instead of verifying the checked-in one")
    args = parser.parse_args()
    try:
        prepare(args.models, args.output or args.models / "amd", args.header)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f"AMD model preparation failed. {error}\n")
