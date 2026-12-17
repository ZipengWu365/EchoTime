#include <torch/extension.h>

torch::Tensor echotime_dtw_cuda(torch::Tensor queries, torch::Tensor bank,
                              int64_t window, bool normalize);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dtw", &echotime_dtw_cuda, "Experimental finite equal-length FP64 CUDA DTW");
}
