"""Measure typical projection inputs of the Medium recognizer for prepare.py.

    python -B tools/amd/calibrate.py --models .work/models --font A.ttf --font B.ttf

RDNA 2 runs its wide projections with 8-bit weights. Rounding a
filter shifts its output by roughly the lost weight times the average input,
so the program moves that shift into the FP32 bias. This build tool records the
average inputs from generated text. It never reads a screenshot. Rerun it only
when a pinned model or its lowering changes, then score
the generated suites of tools/bench/portable_ocr.py again.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

import prepare

TEXT = """The quick brown fox jumps over 13 lazy dogs|Settings|Cancel|Reply all|Unread messages (24)|
File Edit View Help|Total: $1,284.50|2026-12-31 23:59|https://example.org/a?b=1&c=2|user_name@example.org|
İstanbul'da hava güneşli|ÇOK GÜZEL IŞIKLAR|Ayarları kaydet|Bağlantı kesildi, yeniden dene|Öğrenci işleri|
Größe ändern|façade déjà vu|El niño pequeño|Żółta łódź|příliš žluťoučký kůň|smörgåsbord på fjället|
O0 Il1 rn m 5S 8B|if (x != y) { return a[i] + 1; }|100% 3/4 7:45 PM #42 *new* "quoted"|v2.0.1-beta""".replace("\n", "").split("|")
CJK = "设置 取消 保存文件|网络连接失败 请重试|今日は良い天気です|日本語の設定 ファイル|繁體中文 測試頁面".split("|")


def colours(rng):
    paper = rng.choice((255, 250, 240, 225, 45, 30, 18))
    ink = paper + rng.choice((90, 140, 200, 235)) * (-1 if paper > 128 else 1)
    return [tuple(min(255, max(0, level + rng.randint(-14, 14))) for _ in range(3)) for level in (paper, ink)]


def rows(rng, fonts, cjk, count):
    """Yield normalized BGR rows, 48 pixels tall."""
    for i in range(count):
        wide = bool(cjk) and i % 6 == 5
        text = rng.choice(CJK if wide else TEXT)
        size = rng.choice((9, 10, 11, 12, 13, 14, 16, 18, 22, 28, 40))
        font = ImageFont.truetype(str(rng.choice(cjk if wide else fonts)), size)
        left, top, right, bottom = font.getbbox(text)
        pad = rng.randint(1, 3)
        w, h = right - left + 2 * pad, bottom - top + 2 * pad
        paper, ink = colours(rng)
        image = Image.new("RGB", (w, h), paper)
        ImageDraw.Draw(image).text((pad - left, pad - top), text, font=font, fill=ink)
        width = min(1024, max(1, round(48 * w / h / 8)) * 8)
        pixels = np.asarray(image.resize((width, 48), Image.BICUBIC), dtype=np.float32)
        yield (pixels[:, :, ::-1].transpose(2, 0, 1)[None] / 127.5 - 1).astype(np.float32)


def linear(graph, step):
    """Read back a packed 1x1 filter and its bias."""
    inputs, outputs = graph.ch(step.x), step.channels
    packed = np.frombuffer(graph.blob, "<f2", inputs * outputs, step.weights)
    affine = np.frombuffer(graph.blob, "<f4", 2 * outputs, step.affine).reshape(outputs, 2)
    weights = packed.reshape(-1, outputs, 2).transpose(1, 0, 2).reshape(outputs, inputs)
    return weights.astype(np.float32) * affine[:, :1], affine[:, 1]


def measure(raw, inputs_of_model):
    graph = prepare.Lower(raw).lower()
    model = onnx.load_model_from_string(raw)
    names = {slot: name for name, slot in graph.slots.items()}
    shapes = []
    for step in graph.steps:
        inputs = graph.ch(step.x)
        if not prepare.byte_projection(step, inputs):
            continue
        # The converter drops dead channels between an expansion and this
        # projection. Rebuild that input from the lowered expansion.
        expand = graph.steps[step.x - 1]
        rebuilt = expand.op == "conv" and expand.activation == "gelu" and not expand.y
        shapes.append((names[expand.x if rebuilt else step.x], linear(graph, expand) if rebuilt else None, inputs))
    wanted = sorted({name for name, _, _ in shapes})
    del model.graph.output[:]
    model.graph.output.extend(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None) for name in wanted)
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    totals = [np.zeros(inputs) for _, _, inputs in shapes]
    pixels = np.zeros(len(shapes))
    erf = np.vectorize(math.erf, otypes=[np.float32])
    # GELU(x)-max(x,0) is even, smooth and negligible beyond 6. Interpolate it.
    grid = np.linspace(0, 6, 6001, dtype=np.float32)
    tail = grid * .5 * (1 + erf(grid / math.sqrt(2))) - grid
    for row in inputs_of_model:
        values = dict(zip(wanted, session.run(wanted, {session.get_inputs()[0].name: row})))
        for i, (name, layer, inputs) in enumerate(shapes):
            x = values[name]
            channels = layer[0].shape[1] if layer else inputs
            x = np.moveaxis(x, 1, -1) if x.ndim == 4 else x
            prepare.require(x.shape[-1] == channels, "calibration channels")
            x = x.reshape(-1, channels)[::3]  # neighbouring pixels are nearly alike
            if layer:
                x = x @ layer[0].T + layer[1]
                x = np.maximum(x, 0) + np.interp(np.abs(x), grid, tail)
            totals[i] += x.sum(axis=0)
            pixels[i] += len(x)
    return np.concatenate([total / n for total, n in zip(totals, pixels)]).astype("<f2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--font", type=Path, action="append", required=True)
    parser.add_argument("--cjk-font", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=prepare.ROOT)
    args = parser.parse_args()
    pins = prepare.pinned((prepare.ROOT / prepare.MANIFEST).read_bytes())
    for task, name in prepare.MEANS.items():
        source = (args.models / pins[task][0] / "inference.onnx").read_bytes()
        digest = hashlib.sha256(source)
        if digest.hexdigest() != pins[task][1]:
            parser.error(f"{task} does not match its pinned digest")
        means = measure(source, rows(random.Random(20261231), args.font, args.cjk_font, 240))
        path = args.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(digest.digest() + means.tobytes())
        print(f"{task} {len(means)} channel means, {hashlib.sha256(path.read_bytes()).hexdigest()}", flush=True)
