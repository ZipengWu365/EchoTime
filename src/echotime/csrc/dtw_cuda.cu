#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <climits>
#include <cmath>

// One warp per pair; lane l owns i=ceil((s-window)/2)+l on diagonal s.
// Diagonal s-2 uses the same lane for D[i-1,j-1]. On s-1 the top/left
// predecessors are lanes l+delta-1 / l+delta, delta in {0,1}.
// Every lane participates in every shuffle, including out-of-band lanes.
__global__ void dtw_wavefront(const double* queries, const double* bank,
                             double* out, int64_t n, int length,
                             int64_t pairs, int window, bool normalize) {
  const int lane = threadIdx.x & 31;
  const int64_t pair = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (pair >= pairs) return;  // Uniform over the whole warp.
  const double* x = queries + (pair / n) * length;
  const double* y = bank + (pair % n) * length;
  const double inf = CUDART_INF;
  double prev2 = lane == window / 2 ? 0.0 : inf; // Only D[0,0] on s=0.
  double prev1 = inf;                            // s=1: boundary infinity.
  const int one_minus_w = 1 - window;
  int previous_lo = one_minus_w >= 0 ? (one_minus_w + 1) / 2 : one_minus_w / 2;
  for (int s = 2; s <= 2 * length; ++s) {
    const int d = s - window;
    const int lo = d >= 0 ? (d + 1) / 2 : d / 2;
    const int delta = lo - previous_lo;
    const int top_lane = lane + delta - 1;
    const int left_lane = lane + delta;
    double top = __shfl_sync(0xffffffffu, prev1, top_lane & 31);
    double left = __shfl_sync(0xffffffffu, prev1, left_lane & 31);
    if (top_lane < 0 || top_lane >= 32) top = inf;
    if (left_lane < 0 || left_lane >= 32) left = inf;
    const int i = lo + lane, j = s - i;
    double value = inf;
    if (i >= 1 && i <= length && j >= 1 && j <= length && abs(i - j) <= window) {
      const double cost = fabs(__dsub_rn(x[i - 1], y[j - 1]));
      // Reference min order; no approximate arithmetic or atomic reductions.
      double best = left < top ? left : top;
      best = prev2 < best ? prev2 : best;
      value = __dadd_rn(cost, best);
    }
    prev2 = prev1;
    prev1 = value;
    previous_lo = lo;
  }
  if (lane == window / 2)
    out[pair] = normalize ? __ddiv_rn(prev1, double(2 * length)) : prev1;
}

torch::Tensor echotime_dtw_cuda(torch::Tensor queries, torch::Tensor bank,
                              int64_t window, bool normalize) {
  TORCH_CHECK(queries.is_cuda() && bank.is_cuda(), "DTW tensors must be CUDA tensors");
  TORCH_CHECK(queries.device() == bank.device(), "DTW tensors must share a device");
  TORCH_CHECK(queries.scalar_type() == torch::kFloat64 && bank.scalar_type() == torch::kFloat64,
              "DTW tensors must be float64");
  TORCH_CHECK(queries.dim() == 2 && bank.dim() == 2 && queries.size(1) == bank.size(1),
              "DTW tensors must have shape (count, equal_length)");
  TORCH_CHECK(queries.is_contiguous() && bank.is_contiguous(), "DTW tensors must be contiguous");
  TORCH_CHECK(bank.size(1) > 0 && bank.size(1) <= 1000000, "unsupported sequence length");
  TORCH_CHECK(window >= 0 && window <= 31, "CUDA DTW window must be in [0,31]");
  const c10::cuda::CUDAGuard guard(bank.device());
  const int64_t nq = queries.size(0), n = bank.size(0);
  TORCH_CHECK(n == 0 || nq <= (int64_t(INT_MAX) * 4) / n, "CUDA DTW output grid too large");
  auto out = torch::empty({nq, n}, bank.options());
  if (nq == 0 || n == 0) return out;
  const int64_t pairs = nq * n;
  dtw_wavefront<<<(pairs + 3) / 4, 128, 0, c10::cuda::getCurrentCUDAStream(bank.get_device())>>>(
      queries.data_ptr<double>(), bank.data_ptr<double>(), out.data_ptr<double>(), n,
      int(bank.size(1)), pairs, int(window), normalize);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}
