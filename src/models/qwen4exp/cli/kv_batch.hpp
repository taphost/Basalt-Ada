#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// Batch slots (--batch, the server's parallel) run their windows on FP16 or INT8 K/V (resident or streamed) and on
// resident Q4_0 K/V (mode 5 with the rotated merge tail). Other formats (k8v4, streamed q4_0) are refused before the
// weights load. Returns the refusal, empty when `kv` runs with `batch` slots.
inline std::string kv_batch_refusal(const std::string& kv, int batch, int kv_resident = 0) {
    if (batch < 2 || kv == "int8" || kv == "fp16" || (kv == "q4_0" && kv_resident == 0)) return "";
    return "--kv " + kv + (kv == "q4_0" ? " (with --kv-resident)" : "") + " does not run with " +
           std::to_string(batch) +
           " slots (--batch, the server's parallel): batch windows need --kv fp16, --kv int8, or resident --kv q4_0, or use one slot";
}

}  // namespace basalt::models::qwen4exp::cli
