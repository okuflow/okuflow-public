#pragma once

#include <QByteArray>

namespace okuflow::uct {

// Names of the two outputs that replace the full class scores.
inline constexpr char kBestIdOutput[] = "okuflow_best_id";       // int64, rows x steps
inline constexpr char kBestScoreOutput[] = "okuflow_best_score"; // float32, rows x steps

struct GraphEdit {
    bool halfPrecision{}; // FP16 weights and layers behind an FP32 input and output
    bool bestClass{};     // return the best class of each step instead of all scores
};
struct EditedGraph {
    QByteArray model;
    int classes{}; // size of the last output dimension, zero if the graph leaves it open
};
// Edits an already verified PP-OCRv6 graph in memory, so the installed file and
// its pinned SHA-256 stay the only model source. Only the plain structure of
// the pinned graphs is accepted. Anything else throws std::runtime_error, and
// the caller uses the unchanged graph.
EditedGraph EditPaddleGraph(const QByteArray& model, GraphEdit edit);

// IEEE binary16 with rounding to nearest even. Infinity for values out of range.
quint16 HalfFromFloat(float value);

} // namespace okuflow::uct
