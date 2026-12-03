#include "ozaki/blas_dropin.hpp"

#include <atomic>
#include <mutex>

namespace ozaki {

namespace {

struct GlobalConfigState {
    std::mutex mu;
    EngineOptions options;
    std::atomic<uint64_t> epoch{1};

    GlobalConfigState() {
        options.format = Format::INT8;
        options.extra_bits_d = 0;
        options.native_fallback_flops_threshold = 0;
        options.verify_config_on_build = false;
    }
};

GlobalConfigState& global_state() {
    static GlobalConfigState st;
    return st;
}

Engine& thread_local_engine() {
    thread_local Engine eng;
    thread_local uint64_t local_epoch = 0;

    uint64_t cur_epoch = global_state().epoch.load(std::memory_order_acquire);
    if (local_epoch != cur_epoch) {
        EngineOptions copy;
        {
            std::lock_guard<std::mutex> lk(global_state().mu);
            copy = global_state().options;
            cur_epoch = global_state().epoch.load(std::memory_order_relaxed);
        }
        eng.set_options(copy);
        local_epoch = cur_epoch;
    }
    return eng;
}

} // namespace

void set_default_options(const EngineOptions& options) {
    auto& st = global_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.options = options;
    st.epoch.fetch_add(1, std::memory_order_release);
}

EngineOptions get_default_options() {
    auto& st = global_state();
    std::lock_guard<std::mutex> lk(st.mu);
    return st.options;
}

Status dgemm(
    Layout layout,
    Transpose trans_a,
    Transpose trans_b,
    size_t M, size_t N, size_t K,
    double alpha,
    const double* A, size_t lda,
    const double* B, size_t ldb,
    double beta,
    double* C, size_t ldc) {
    return thread_local_engine().dgemm(
        layout, trans_a, trans_b, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
}

Status matmul(
    size_t M, size_t N, size_t K,
    const double* A,
    const double* B,
    double* C) {
    return thread_local_engine().matmul(M, N, K, A, B, C);
}

} // namespace ozaki

extern "C" {

void ozaki_cblas_dgemm(
    ozaki_cblas_layout_t layout,
    ozaki_cblas_transpose_t transa,
    ozaki_cblas_transpose_t transb,
    int M, int N, int K,
    double alpha,
    const double* A, int lda,
    const double* B, int ldb,
    double beta,
    double* C, int ldc) {
    if (M <= 0 || N <= 0 || K < 0 || lda <= 0 || ldb <= 0 || ldc <= 0) return;
    ozaki::Layout lay = (layout == OZAKI_ROW_MAJOR) ? ozaki::Layout::RowMajor : ozaki::Layout::ColMajor;
    ozaki::Transpose ta = (transa == OZAKI_NO_TRANS) ? ozaki::Transpose::NoTrans : ozaki::Transpose::Trans;
    ozaki::Transpose tb = (transb == OZAKI_NO_TRANS) ? ozaki::Transpose::NoTrans : ozaki::Transpose::Trans;

    (void)ozaki::dgemm(
        lay, ta, tb,
        static_cast<size_t>(M), static_cast<size_t>(N), static_cast<size_t>(K),
        alpha, A, static_cast<size_t>(lda),
        B, static_cast<size_t>(ldb),
        beta, C, static_cast<size_t>(ldc));
}

int ozaki_configure(int format_id, unsigned int extra_bits_d, unsigned long long native_fallback_flops) {
    if (format_id < 0 || format_id > static_cast<int>(ozaki::Format::E2M1)) {
        return static_cast<int>(ozaki::Status::InvalidArgument);
    }
    ozaki::EngineOptions opt = ozaki::get_default_options();
    opt.format = static_cast<ozaki::Format>(format_id);
    opt.extra_bits_d = extra_bits_d;
    opt.native_fallback_flops_threshold = static_cast<uint64_t>(native_fallback_flops);
    ozaki::set_default_options(opt);
    return 0;
}

} // extern "C"
