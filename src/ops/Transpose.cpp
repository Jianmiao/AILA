#include "Ops.hpp"
#include "core/AurexBridge.hpp"
#include <stdexcept>

namespace ops {

void transpose(Context& ctx, Tensor& src, Tensor& dst) {
    if (src.dtype() != alia::DType::bf16 &&
        src.dtype() != alia::DType::f16 &&
        src.dtype() != alia::DType::f32) {
        throw std::runtime_error("Unsupported data type for transpose");
    }
    aurex::transpose_2d(ctx.aurex(),
                        alia::aurex_bridge::to_tensor_view(src),
                        alia::aurex_bridge::to_tensor_view(dst));
}

} // namespace ops
