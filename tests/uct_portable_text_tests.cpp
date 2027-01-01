// Text recognition code shared by the DirectML and native AMD paths. Needs no
// model, graphics card, font or window.
#include "okuflow/common/uct_paddle.hpp"
#include "../src/common/uct_onnx_edit.hpp"
#include "../src/common/uct_portable.hpp"

#include <QImage>
#include <QtTest>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace okuflow;
using namespace okuflow::uct;

namespace {

// Just enough of the ONNX file format for a two-layer graph.
void Varint(QByteArray& out, quint64 value)
{
    for (; value >= 0x80; value >>= 7) out.append(char(value | 0x80));
    out.append(char(value));
}
void Number(QByteArray& out, int field, quint64 value)
{
    Varint(out, quint64(field) << 3);
    Varint(out, value);
}
void Bytes(QByteArray& out, int field, const QByteArray& value)
{
    Varint(out, quint64(field) << 3 | 2);
    Varint(out, quint64(value.size()));
    out.append(value);
}
QByteArray Node(const QByteArray& op, const QList<QByteArray>& inputs, const QByteArray& output)
{
    QByteArray out;
    for (const auto& input : inputs) Bytes(out, 1, input);
    Bytes(out, 2, output);
    Bytes(out, 4, op);
    return out;
}
QByteArray Interface(const QByteArray& name, int type, const QList<int>& dimensions)
{
    QByteArray shape, tensor, wrapped, out;
    for (const int size : dimensions) {
        QByteArray dimension;
        if (size) Number(dimension, 1, quint64(size));
        Bytes(shape, 1, dimension);
    }
    Number(tensor, 1, quint64(type));
    Bytes(tensor, 2, shape);
    Bytes(wrapped, 1, tensor);
    Bytes(out, 1, name);
    Bytes(out, 2, wrapped);
    return out;
}
QByteArray Weight(const QByteArray& name, const QList<float>& values)
{
    QByteArray out, raw(qsizetype(values.size() * 4), Qt::Uninitialized);
    std::memcpy(raw.data(), values.constData(), std::size_t(raw.size()));
    Number(out, 1, quint64(values.size()));
    Number(out, 2, 1);
    Bytes(out, 8, name);
    Bytes(out, 9, raw);
    return out;
}
QByteArray Model(const QByteArray& op = "MatMul", float weight = 1.5f, int inputs = 1, const QByteArray& last = "Softmax")
{
    QByteArray graph, model;
    Bytes(graph, 1, Node(op, {"x", "w"}, "hidden"));
    Bytes(graph, 1, Node(last, {"hidden"}, "scores"));
    Bytes(graph, 5, Weight("w", {weight, -2.f}));
    for (int i = 0; i < inputs; ++i) Bytes(graph, 11, Interface("x", 1, {0, 3, 48, 0}));
    Bytes(graph, 12, Interface("scores", 1, {0, 0, 7}));
    Number(model, 1, 8); // format version
    Bytes(model, 7, graph);
    return model;
}

// The sampling rule as written before it was made faster.
float Sample(const QImage& image, float x, float y, int channel)
{
    x = std::clamp(x, 0.f, image.width() - 1.f);
    y = std::clamp(y, 0.f, image.height() - 1.f);
    const int ix = int(x), iy = int(y), jx = std::min(ix + 1, image.width() - 1), jy = std::min(iy + 1, image.height() - 1);
    const auto a = image.constScanLine(iy), b = image.constScanLine(jy);
    const float top = a[ix * 4 + channel] * (1 - (x - ix)) + a[jx * 4 + channel] * (x - ix);
    const float bottom = b[ix * 4 + channel] * (1 - (x - ix)) + b[jx * 4 + channel] * (x - ix);
    return top * (1 - (y - iy)) + bottom * (y - iy);
}
QImage Noise(QSize size)
{
    QImage image(size, QImage::Format_ARGB32);
    quint32 state = 12345;
    for (int y = 0; y < size.height(); ++y)
        for (int x = 0; x < size.width(); ++x)
            image.setPixel(x, y, 0xff000000u | (state = state * 1664525u + 1013904223u) >> 8);
    return image;
}
PaddleQuad Line(double x, double y, double width, double height, double slant = 0)
{
    return {{{QPointF(x, y), QPointF(x + width, y + slant), QPointF(x + width, y + height + slant), QPointF(x, y + height)}}, .9f};
}

// Answers each row with one letter that depends on its text width.
class FakeRows final : public PaddleInferenceSession {
public:
    PaddleTensor Run(std::span<const float>, std::span<const std::int64_t>) override { throw std::logic_error("unused"); }
    int RowCapacity() const override { return 2; }
    int RowWidth(int valid) const override { return valid <= 256 ? 256 : 1024; }
    PaddleBestSteps ReadRows(std::span<const float> pixels, int rows, int width) override
    {
        if (pixels.size() != std::size_t(rows) * 3 * 48 * width) throw std::logic_error("row size");
        calls.push_back({rows, width});
        PaddleBestSteps out{rows, width / 8, classes, std::vector<PaddleStep>(std::size_t(rows) * width / 8)};
        for (int row = 0; row < rows; ++row) {
            const auto* line = pixels.data() + std::size_t(row) * 3 * 48 * width;
            int valid = width;
            while (valid && line[valid - 1] == 0.f) --valid;
            out.best[std::size_t(row) * width / 8] = {valid > 256 ? 3 : valid > 100 ? 2 : 1, .9f};
            // Beyond the text. It must never reach the result.
            out.best[std::size_t(row + 1) * width / 8 - 1] = {4, .9f};
        }
        if (cancel) cancel->store(true);
        return out;
    }
    std::vector<std::pair<int, int>> calls;
    std::atomic<bool>* cancel{};
    int classes{5};
};

QStringList Words(const QVector<RecognizedLine>& lines)
{
    QStringList words;
    for (const auto& line : lines)
        for (const auto& word : line.words) words.push_back(word.text);
    return words;
}
} // namespace

class UctPortableTextTests final : public QObject {
    Q_OBJECT
private slots:
    void halfPrecisionRoundsToNearestEven()
    {
        const auto inf = std::numeric_limits<float>::infinity();
        const QList<std::pair<float, int>> cases{
            {0.f, 0x0000}, {-0.f, 0x8000}, {1.f, 0x3c00}, {-2.f, 0xc000}, {65504.f, 0x7bff}, {65519.f, 0x7bff},
            {65520.f, 0x7c00}, {inf, 0x7c00}, {-inf, 0xfc00}, {0x1p-14f, 0x0400}, {0x1p-24f, 0x0001},
            {0x1p-25f, 0x0000}, {0x1.8p-25f, 0x0001}, {0x1.002p0f, 0x3c00}, {0x1.006p0f, 0x3c02}, {0x1.ff8p-15f, 0x03ff}, {0x1.ffcp-15f, 0x0400}};
        for (const auto& [value, half] : cases) QCOMPARE(int(HalfFromFloat(value)), half);
        QCOMPARE(HalfFromFloat(std::numeric_limits<float>::quiet_NaN()) & 0x7e00, 0x7e00);
    }
    void graphEditKeepsInterfaceAndRejectsUnknownGraphs()
    {
        const auto model = Model();
        const auto best = EditPaddleGraph(model, {false, true});
        QCOMPARE(best.classes, 7);
        QVERIFY(best.model.contains(kBestIdOutput) && best.model.contains(kBestScoreOutput));
        QVERIFY(best.model.contains(Weight("w", {1.5f, -2.f}))); // weights stay FP32
        const auto half = EditPaddleGraph(model, {true, true});
        QVERIFY(!half.model.contains(Weight("w", {1.5f, -2.f})));
        QVERIFY(half.model.contains(QByteArray::fromHex("003e00c0"))); // 1.5 and -2 as FP16
        // The probabilities stay FP32: their last step reads converted values.
        QVERIFY(half.model.contains(Node("Softmax", {"okuflow_logits"}, "scores")));
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, EditPaddleGraph(Model("MatMul", 1.f, 1, "Sigmoid"), {true, true}));
        const auto detector = EditPaddleGraph(model, {true, false});
        QVERIFY(!detector.model.contains(kBestIdOutput));
        QVERIFY(detector.model.contains("scores"));
        QCOMPARE(EditPaddleGraph(model, {}).model.size(), model.size());

        QVERIFY_THROWS_EXCEPTION(std::runtime_error, EditPaddleGraph({}, {true, true}));
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, EditPaddleGraph(model.chopped(3), {true, true}));
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, EditPaddleGraph(Model("Cast"), {true, true}));
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, EditPaddleGraph(Model("MatMul", 1e6f), {true, true}));
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, EditPaddleGraph(Model("MatMul", 1.f, 2), {true, true}));
    }
    void bestClassDecodingEqualsFullDecoding()
    {
        const QStringList dictionary{"", "n", "o", "t", " "};
        const QList<int> ids{0, 1, 1, 0, 2, 3, 3, 4, 4, 0, 2, 0, 2, 1};
        std::vector<float> scores(std::size_t(ids.size()) * 5, .02f);
        std::vector<PaddleStep> best;
        for (int i = 0; i < ids.size(); ++i) {
            const float score = .5f + .03f * i;
            scores[std::size_t(i) * 5 + ids[i]] = score;
            best.push_back({ids[i], score});
        }
        const auto quad = Line(10, 20, 300, 40);
        const auto full = PaddleDecode(scores, int(ids.size()), 5, quad, dictionary);
        const auto compact = PaddleDecodeBest(best, quad, dictionary);
        QCOMPARE(Words({compact}), (QStringList{"not", "oon"}));
        QCOMPARE(full.words.size(), compact.words.size());
        for (qsizetype i = 0; i < full.words.size(); ++i) {
            QCOMPARE(full.words[i].text, compact.words[i].text);
            QCOMPARE(full.words[i].boundsPx, compact.words[i].boundsPx);
            QCOMPARE(full.words[i].confidence, compact.words[i].confidence);
        }
        best[3].id = 5; // outside the dictionary
        QVERIFY(PaddleDecodeBest(best, quad, dictionary).words.isEmpty());
    }
    void fastSamplingMatchesTheReference()
    {
        const auto image = Noise({97, 61});
        constexpr float mean[]{.485f, .456f, .406f}, deviation[]{.229f, .224f, .225f};
        for (const QSize target : {QSize(32, 32), QSize(97, 61), QSize(160, 96)}) {
            const auto values = PaddleNormalize(image, target, true);
            const auto plane = std::size_t(target.width()) * target.height();
            QCOMPARE(values.size(), plane * 3);
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < target.height(); ++y)
                    for (int x = 0; x < target.width(); ++x) {
                        const float v = Sample(image, (x + .5f) * 97 / target.width() - .5f, (y + .5f) * 61 / target.height() - .5f, c) / 255.f;
                        QVERIFY(std::abs(values[c * plane + std::size_t(y) * target.width() + x] - (v - mean[c]) / deviation[c]) < 1e-4f);
                    }
        }
        // A slanted line that reaches over the picture edge.
        const auto quad = Line(-4, 8, 110, 20, 15);
        const auto values = PaddleRectify(image, quad, 256, 200);
        QCOMPARE(values.size(), std::size_t(3 * 48 * 256));
        for (int c = 0; c < 3; ++c)
            for (int y = 0; y < 48; ++y)
                for (int x = 0; x < 256; ++x) {
                    const float value = values[std::size_t((c * 48 + y) * 256 + x)];
                    if (x >= 200) {
                        QCOMPARE(value, 0.f);
                        continue;
                    }
                    const double u = (x + .5) / 200, v = (y + .5) / 48;
                    const float expected = (Sample(image, float(-4 + 110 * u) - .5f, float(8 + 15 * u + 20 * v) - .5f, c) / 255 - .5f) * 2;
                    QVERIFY2(std::abs(value - expected) < 1e-3f, qPrintable(QString("%1 %2 %3").arg(c).arg(x).arg(y)));
                }
    }
    void rowsKeepReadingOrder()
    {
        const auto image = Noise({900, 300});
        const QStringList dictionary{"", "a", "b", "c", "X"};
        // Detected order: short, long, middle, long, short.
        const QVector<PaddleQuad> quads{Line(5, 5, 40, 40), Line(5, 50, 600, 40), Line(5, 100, 150, 40), Line(5, 150, 700, 40),
                                        Line(5, 200, 42, 40), Line(5, 250, 1, 1)};
        FakeRows session;
        std::atomic<bool> cancelled{false};
        QVector<RecognizedLine> lines;
        const auto append = [&](RecognizedLine line) { lines.push_back(std::move(line)); };
        QVERIFY(PaddleReadRows(session, image, quads, dictionary, cancelled, append));
        QCOMPARE(Words(lines), (QStringList{"a", "c", "b", "c", "a"}));
        QCOMPARE(session.calls, (std::vector<std::pair<int, int>>{{2, 1024}, {2, 256}, {1, 256}}));

        // A cancelled job stops before the next call and hands over nothing.
        lines.clear();
        session.calls.clear();
        session.cancel = &cancelled;
        QVERIFY(!PaddleReadRows(session, image, quads, dictionary, cancelled, append));
        QCOMPARE(session.calls.size(), 1u);
        QVERIFY(lines.isEmpty());

        FakeRows wrong;
        wrong.classes = 6;
        cancelled = false;
        QVERIFY_THROWS_EXCEPTION(std::runtime_error, PaddleReadRows(wrong, image, quads, dictionary, cancelled, append));
        QVERIFY(lines.isEmpty());
    }
    void amdFailsWithAReasonWithoutItsModels()
    {
        QTemporaryDir empty;
        try {
            OpenAmdSessions(empty.path(), {});
            QFAIL("The AMD path opened without models.");
        } catch (const std::exception& error) {
            QVERIFY(std::strlen(error.what()) > 10);
            qInfo() << error.what();
        }
    }
};

QTEST_GUILESS_MAIN(UctPortableTextTests)
#include "uct_portable_text_tests.moc"
