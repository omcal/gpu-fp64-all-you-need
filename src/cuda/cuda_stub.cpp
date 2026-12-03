#include "ozaki/cuda_backend.hpp"

namespace ozaki {
namespace cuda {

Status query_device_info(DeviceInfo& out_info, int /*device_id*/) {
    out_info = DeviceInfo{};
    return Status::BackendError; // Built without OZAKI_ENABLE_CUDA
}

} // namespace cuda
} // namespace ozaki
