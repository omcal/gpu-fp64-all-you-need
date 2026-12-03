#pragma once

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <string>

namespace ozaki {

enum class Status : int {
    Ok = 0,
    InvalidArgument = 1,
    InvalidConfiguration = 2,
    PrecisionExceeded = 3,      // K > kappa_rec or epilogue overflow
    AccumulatorOverflow = 4,    // K > kappa_acc without slabbing
    NoFeasibleScheme = 5,
    UnsupportedFormat = 6,
    BackendError = 7,
    OutOfMemory = 8
};

const char* status_to_string(Status s) noexcept;

inline std::ostream& operator<<(std::ostream& os, Status s) {
    return os << status_to_string(s);
}

enum class Layout : int {
    RowMajor = 0,
    ColMajor = 1
};

enum class Transpose : int {
    NoTrans = 0,
    Trans = 1
};

enum class Format : int {
    INT8 = 0,   // {-128, ..., 127}, e_S = 0 (Primary sm_72+ INT32 Tensor Core IMMA format)
    INT4 = 1,   // {-8, ..., 7}, e_S = 0
    E4M3 = 2,   // OCP FP8 E4M3FN, e_S = 9
    E5M2 = 3,   // IEEE FP8 E5M2, e_S = 16
    E2M3 = 4,   // OCP FP6 E2M3, e_S = 3
    E3M2 = 5,   // OCP FP6 E3M2, e_S = 4
    E2M1 = 6,   // OCP FP4 E2M1, e_S = 1
    Custom = 7
};

const char* format_to_string(Format fmt) noexcept;

inline std::ostream& operator<<(std::ostream& os, Format fmt) {
    return os << format_to_string(fmt);
}

enum class AccumulatorType : int {
    INT32 = 0,  // Exact integer range [-Lambda, Lambda], Lambda = 2^31 - 1
    FP32 = 1    // Exact integer range [-Lambda, Lambda], Lambda = 2^24
};

inline int64_t accumulator_bound(AccumulatorType acc) noexcept {
    return (acc == AccumulatorType::INT32)
        ? ((int64_t{1} << 31) - 1)
        : (int64_t{1} << 24);
}

inline AccumulatorType default_accumulator(Format fmt) noexcept {
    return (fmt == Format::INT8 || fmt == Format::INT4)
        ? AccumulatorType::INT32
        : AccumulatorType::FP32;
}

enum class EpilogueOrder : int {
    ReduceThenCombine = 0,  // R |> C (Eq. 11a), required for all float configs at large K
    CombineThenReduce = 1   // C |> R (Eq. 11b), adds K-dependent kappa_com cap
};

enum class SchoolbookGrouping : int {
    PerGroup = 0,  // Equal-weight cross products share one accumulator
    PerGemm = 1    // Every cross product gets its own accumulator
};

enum class FormKind : int {
    OneLimb = 0,
    Schoolbook = 1,
    Toom2 = 2,
    Toom3 = 3,
    Subset3 = 4,
    CustomTable = 5
};

} // namespace ozaki
