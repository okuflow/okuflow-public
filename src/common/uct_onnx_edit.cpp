#include "uct_onnx_edit.hpp"

#include <bit>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// The ONNX file format is a Protocol Buffers message. The few fields used here
// are listed in onnx.proto and have not changed since the first version.
namespace okuflow::uct {
namespace {

constexpr int kFloat = 1, kInt64 = 7, kHalf = 10; // TensorProto.DataType
constexpr char kHalfInput[] = "okuflow_input_half", kHalfOutput[] = "okuflow_output_half",
               kFloatLogits[] = "okuflow_logits";

[[noreturn]] void Unexpected(const char* detail)
{
    throw std::runtime_error(std::string("Unexpected PaddleOCR graph: ") + detail + ".");
}

struct Field {
    unsigned number{}, wire{};
    std::uint64_t value{};   // varint
    std::string_view bytes;  // length-delimited, or the four or eight raw bytes
    std::string_view whole;  // including its key, for an unchanged copy
};

std::uint64_t Varint(std::string_view& data)
{
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 64 && !data.empty(); shift += 7) {
        const auto byte = static_cast<unsigned char>(data.front());
        data.remove_prefix(1);
        value |= std::uint64_t(byte & 0x7f) << shift;
        if (!(byte & 0x80)) return value;
    }
    Unexpected("truncated number");
}

std::vector<Field> Fields(std::string_view data)
{
    std::vector<Field> result;
    while (!data.empty()) {
        const auto start = data;
        Field field;
        const auto key = Varint(data);
        field.number = unsigned(key >> 3);
        field.wire = unsigned(key & 7);
        std::uint64_t size = 0;
        if (field.wire == 0) field.value = Varint(data);
        else if (field.wire == 1) size = 8;
        else if (field.wire == 2) size = Varint(data);
        else if (field.wire == 5) size = 4;
        else Unexpected("field type");
        if (size > data.size()) Unexpected("truncated field");
        field.bytes = data.substr(0, std::size_t(size));
        data.remove_prefix(std::size_t(size));
        field.whole = start.substr(0, start.size() - data.size());
        result.push_back(field);
    }
    return result;
}

void PutVarint(std::string& out, std::uint64_t value)
{
    for (; value >= 0x80; value >>= 7) out += char(value | 0x80);
    out += char(value);
}
void PutNumber(std::string& out, unsigned number, std::uint64_t value)
{
    PutVarint(out, number << 3);
    PutVarint(out, value);
}
void PutBytes(std::string& out, unsigned number, std::string_view value)
{
    PutVarint(out, number << 3 | 2);
    PutVarint(out, value.size());
    out += value;
}

std::string Attribute(std::string_view name, std::int64_t value)
{
    std::string out;
    PutBytes(out, 1, name);
    PutNumber(out, 3, std::uint64_t(value));
    PutNumber(out, 20, 2); // INT
    return out;
}
std::string Axes(std::int64_t value)
{
    std::string out;
    PutBytes(out, 1, "axes");
    PutNumber(out, 8, std::uint64_t(value));
    PutNumber(out, 20, 7); // INTS
    return out;
}
std::string Node(std::string_view op, std::string_view input, std::string_view output,
                 std::initializer_list<std::string> attributes)
{
    std::string out;
    PutBytes(out, 1, input);
    PutBytes(out, 2, output);
    PutBytes(out, 3, output);
    PutBytes(out, 4, op);
    for (const auto& attribute : attributes) PutBytes(out, 5, attribute);
    return out;
}
std::string OutputInfo(std::string_view name, int type)
{
    std::string tensor, wrapped, open, out;
    PutNumber(tensor, 1, std::uint64_t(type));
    PutBytes(open, 1, {}); // rows
    PutBytes(open, 1, {}); // steps
    PutBytes(tensor, 2, open);
    PutBytes(wrapped, 1, tensor);
    PutBytes(out, 1, name);
    PutBytes(out, 2, wrapped);
    return out;
}

std::string_view Name(std::string_view message, unsigned number)
{
    for (const auto& field : Fields(message))
        if (field.number == number && field.wire == 2) return field.bytes;
    Unexpected("missing name");
}

struct Interface {
    int type{}, last{};
};
// Element type and last fixed dimension of a graph input or output.
Interface Describe(std::string_view info)
{
    Interface result;
    for (const auto& type : Fields(info)) {
        if (type.number != 2 || type.wire != 2) continue;
        for (const auto& tensor : Fields(type.bytes)) {
            if (tensor.number != 1 || tensor.wire != 2) continue;
            for (const auto& field : Fields(tensor.bytes)) {
                if (field.number == 1 && field.wire == 0) result.type = int(field.value);
                if (field.number != 2 || field.wire != 2) continue;
                for (const auto& dimension : Fields(field.bytes)) {
                    result.last = 0;
                    if (dimension.number != 1 || dimension.wire != 2) continue;
                    for (const auto& size : Fields(dimension.bytes))
                        if (size.number == 1 && size.wire == 0) result.last = int(size.value);
                }
            }
        }
    }
    return result;
}

std::string HalfTensor(std::string_view tensor)
{
    std::string out, values;
    const auto convert = [&](std::string_view raw) {
        if (raw.size() % 4) Unexpected("weight size");
        values.reserve(values.size() + raw.size() / 2);
        for (std::size_t i = 0; i < raw.size(); i += 4) {
            float value;
            std::memcpy(&value, raw.data() + i, 4);
            const auto half = HalfFromFloat(value);
            if ((half & 0x7c00) == 0x7c00) Unexpected("weight out of range");
            values += char(half & 0xff);
            values += char(half >> 8);
        }
    };
    for (const auto& field : Fields(tensor)) {
        switch (field.number) {
        case 1: case 8: case 12: out += field.whole; break; // dimensions, name, description
        case 2: break;                                      // data type
        case 4: case 9: convert(field.bytes); break;        // float_data, raw_data
        default: Unexpected("weight storage");
        }
    }
    PutNumber(out, 2, kHalf);
    PutBytes(out, 9, values);
    return out;
}

} // namespace

quint16 HalfFromFloat(float value)
{
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = quint16(bits >> 16 & 0x8000);
    const auto magnitude = bits & 0x7fffffff;
    if (magnitude > 0x7f800000) return quint16(sign | 0x7e00);
    if (magnitude >= 0x47800000) return quint16(sign | 0x7c00);
    // The value is mantissa * 2^(exponent - 150). A half keeps 11 of the 24
    // bits, or fewer below its smallest normal value of 2^-14.
    const auto exponent = magnitude >> 23;
    if (exponent < 102) return sign;
    const auto mantissa = (magnitude & 0x7fffff) | 0x800000;
    const unsigned drop = exponent >= 113 ? 13 : 126 - exponent;
    auto rounded = mantissa >> drop;
    const auto rest = mantissa & ((1u << drop) - 1), middle = 1u << (drop - 1);
    if (rest > middle || (rest == middle && (rounded & 1))) ++rounded;
    // A carry out of the mantissa correctly moves to the next exponent.
    if (exponent >= 113) rounded += (exponent - 113) << 10;
    return quint16(sign | rounded);
}

EditedGraph EditPaddleGraph(const QByteArray& model, GraphEdit edit)
{
    const std::string_view source(model.constData(), std::size_t(model.size()));
    std::string_view graph;
    std::string result;
    result.reserve(source.size() / (edit.halfPrecision ? 2 : 1) + 4096);
    for (const auto& field : Fields(source)) {
        if (field.number != 7) {
            result += field.whole;
        } else {
            if (field.wire != 2 || !graph.empty()) Unexpected("graph");
            graph = field.bytes;
        }
    }
    const auto parts = Fields(graph);
    std::string_view input, output;
    int classes = 0;
    std::set<std::string_view> keepFloat; // resize factors are FP32 by definition
    for (const auto& part : parts) {
        if (part.number == 11) {
            if (!input.empty()) Unexpected("several inputs");
            input = Name(part.bytes, 1);
            if (Describe(part.bytes).type != kFloat) Unexpected("input type");
        } else if (part.number == 12) {
            if (!output.empty()) Unexpected("several outputs");
            output = Name(part.bytes, 1);
            const auto shape = Describe(part.bytes);
            if (shape.type != kFloat) Unexpected("output type");
            classes = shape.last;
        } else if (part.number == 1) {
            const auto op = Name(part.bytes, 4);
            if (op == "Cast" || op == "Constant" || op == "ConstantOfShape") Unexpected("typed operation");
            if (op != "Resize") continue;
            unsigned index = 0;
            for (const auto& field : Fields(part.bytes))
                if (field.number == 1 && index++) keepFloat.insert(field.bytes);
        }
    }
    if (input.empty() || output.empty()) Unexpected("model interface");

    std::string body;
    body.reserve(graph.size() / (edit.halfPrecision ? 2 : 1) + 4096);
    if (edit.halfPrecision) PutBytes(body, 1, Node("Cast", input, kHalfInput, {Attribute("to", kHalf)}));
    for (const auto& part : parts) {
        if (part.number == 1 && edit.halfPrecision) {
            std::string node;
            // The last step turns FP16 values into FP32 probabilities. FP16
            // rounds everything above 0.9998 to one. Words from overlapping
            // regions then tie, and a cut word can replace the whole one.
            if (edit.bestClass && Name(part.bytes, 2) == output) {
                if (Name(part.bytes, 4) != "Softmax") Unexpected("last operation");
                PutBytes(body, 1, Node("Cast", Name(part.bytes, 1), kFloatLogits, {Attribute("to", kFloat)}));
                for (const auto& field : Fields(part.bytes))
                    if (field.number == 1) PutBytes(node, 1, kFloatLogits);
                    else node += field.whole;
                PutBytes(body, 1, node);
                continue;
            }
            for (const auto& field : Fields(part.bytes)) {
                const bool name = field.number == 1 || field.number == 2;
                if (name && field.bytes == input) PutBytes(node, field.number, kHalfInput);
                else if (name && field.bytes == output) PutBytes(node, field.number, kHalfOutput);
                else node += field.whole;
            }
            PutBytes(body, 1, node);
        } else if (part.number == 5 && edit.halfPrecision) {
            int type = 0;
            for (const auto& field : Fields(part.bytes))
                if (field.number == 2) type = int(field.value);
            if (type == kFloat && !keepFloat.contains(Name(part.bytes, 8))) PutBytes(body, 5, HalfTensor(part.bytes));
            else if (type == kFloat || type == kInt64) body += part.whole;
            else Unexpected("weight type");
        } else if (part.number == 12 && edit.bestClass) {
            continue; // replaced below
        } else if (part.number == 13 && edit.halfPrecision) {
            continue; // the recorded FP32 types of inner values no longer apply
        } else {
            body += part.whole;
        }
    }
    if (edit.bestClass) {
        PutBytes(body, 1, Node("ArgMax", output, kBestIdOutput, {Attribute("axis", 2), Attribute("keepdims", 0)}));
        PutBytes(body, 1, Node("ReduceMax", output, kBestScoreOutput, {Axes(2), Attribute("keepdims", 0)}));
        PutBytes(body, 12, OutputInfo(kBestIdOutput, kInt64));
        PutBytes(body, 12, OutputInfo(kBestScoreOutput, kFloat));
    } else if (edit.halfPrecision) {
        PutBytes(body, 1, Node("Cast", kHalfOutput, output, {Attribute("to", kFloat)}));
    }
    PutBytes(result, 7, body);
    return {QByteArray(result.data(), qsizetype(result.size())), classes};
}

} // namespace okuflow::uct
