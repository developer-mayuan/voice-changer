// rvc-native: a stand-in for the Metal backend that needs no model and no GPU, for tests of what is built on the engine.
// It returns the end of its window unchanged, so the output has to be the input, sample by sample.
// Build with it in place of src/rvcn_metal_backend.mm.  The tests of server-core that need it run with RVCN_TEST_ECHO=1.
// synth_path tells which conversions fail: "3 5" lets the 3rd and the 5th fail, "" none.
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#include "rvcn/backend_iface.h"
#include "rvcn/rvcn.h"

namespace {

struct Echo {
  int window = 0, out = 0, calls = 0;
  std::set<int> fails;
};

int process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto& e = *static_cast<Echo*>(self);
  std::memcpy(out, window + (e.window - e.out), sizeof(float) * size_t(e.out));
  std::memset(times, 0, 4 * sizeof(double));
  if (!e.fails.count(++e.calls)) return RVCN_OK;
  std::snprintf(err, errn, "made-up failure %d", e.calls);
  return RVCN_ERR_RUNTIME;
}
int nothing(void*, char*, size_t) { return RVCN_OK; }
void destroy(void* self) { delete static_cast<Echo*>(self); }

}  // namespace

extern "C" int rvcn_metal_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char*, size_t) {
  auto* e = new Echo;
  e->window = p->window_samples;
  e->out = p->block_samples + 960;  // chunk + crossfade (50 ms) + sola (10 ms)
  std::istringstream plan(p->synth_path ? p->synth_path : "");
  for (int n; plan >> n;) e->fails.insert(n);
  out->self = e;
  out->sample_rate = 16000;
  out->samples_per_frame = 160;
  out->out_samples = e->out;
  out->n_speakers = 1;
  out->process_window = process;
  out->reset = nothing;
  out->resume = nothing;
  out->destroy = destroy;
  return RVCN_OK;
}
