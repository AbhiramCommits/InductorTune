// InductorTune fast simulator core.
//
// Accumulates the per-tile compute / DMA / latency cost of the cache-less
// accelerator model. The Python fallback in inductortune/sim_core.py executes
// the identical arithmetic; the two paths must agree to within 1e-6 relative
// error (see tests/test_cost_model.py).
//
// Built automatically with torch.utils.cpp_extension.load().

#include <torch/extension.h>

#include <vector>

std::vector<double> simulate_tile_loop(int64_t blocks, int64_t steps,
                                       double flops_per_step,
                                       double bytes_per_step,
                                       double peak_flops_per_ns,
                                       double dma_bytes_per_ns,
                                       double latency_ns,
                                       int64_t transfers_per_step,
                                       double overlap_factor) {
  double compute_ns = 0.0;
  double dma_ns = 0.0;
  double latency_total_ns = 0.0;

  for (int64_t b = 0; b < blocks; ++b) {
    for (int64_t s = 0; s < steps; ++s) {
      compute_ns += flops_per_step / peak_flops_per_ns;
      dma_ns += bytes_per_step / dma_bytes_per_ns;
      latency_total_ns +=
          latency_ns * static_cast<double>(transfers_per_step);
    }
  }
  const double latency = latency_total_ns * overlap_factor;
  return {compute_ns, dma_ns, latency, compute_ns + dma_ns + latency};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("simulate_tile_loop", &simulate_tile_loop,
        "Accumulate compute/DMA/latency ns over a tile loop",
        pybind11::arg("blocks"), pybind11::arg("steps"),
        pybind11::arg("flops_per_step"), pybind11::arg("bytes_per_step"),
        pybind11::arg("peak_flops_per_ns"), pybind11::arg("dma_bytes_per_ns"),
        pybind11::arg("latency_ns"), pybind11::arg("transfers_per_step"),
        pybind11::arg("overlap_factor"));
}
