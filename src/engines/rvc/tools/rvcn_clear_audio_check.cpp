// rvc-native: check of rvcn_stream_clear_audio (nothing of the audio stays in the buffers of the stream).
//   rvcn_clear_audio_check
// Needs no model: the backend here returns the end of its window unchanged and keeps a copy of the window, as a GPU
// backend does, and the level of the last four windows, as one keeps the pitch.  It takes the place of the Metal backend.
// The source of the stream is included, not linked, because the check looks into its buffers.
// Exit code: the number of failed lines.
#include "../src/rvcn_stream.cpp"

namespace {

std::vector<float> g_window;           // what the backend was given last
std::vector<float> g_history(4, 0.f);  // what the backend remembers from one window to the next
std::vector<float> g_used;             // the history as it went into the last conversion
int g_out = 0;
bool g_fail = false, g_fail_reset = false;
int g_resets = 0;

int echo(void*, const float* window, float* out, double* times, char* err, size_t errn) {
  if (g_fail) {
    std::snprintf(err, errn, "the converter failed");
    return RVCN_ERR_RUNTIME;
  }
  std::copy(window, window + g_window.size(), g_window.begin());
  std::rotate(g_history.begin(), g_history.begin() + 1, g_history.end());
  g_history.back() = *std::max_element(window, window + g_window.size());
  g_used = g_history;
  std::copy(window + (g_window.size() - size_t(g_out)), window + g_window.size(), out);
  std::fill(times, times + 4, 0.0);
  return RVCN_OK;
}
int reset(void*, char* err, size_t errn) {
  if (g_fail_reset) {
    std::snprintf(err, errn, "the reset failed");
    return RVCN_ERR_RUNTIME;
  }
  ++g_resets;
  std::fill(g_history.begin(), g_history.end(), 0.f);
  return RVCN_OK;
}
int nothing(void*, char*, size_t) { return RVCN_OK; }

int g_failed = 0;
void line(const char* what, bool ok) {
  std::printf("%-88s %s\n", what, ok ? "ok" : "FAIL");
  g_failed += !ok;
}

bool holds(const std::vector<float>& v) {
  return std::any_of(v.begin(), v.end(), [](float x) { return x != 0.f; });
}

rvcn_stream* stream(int rate) {
  rvcn_stream_config c;
  rvcn_stream_config_init(&c);
  c.backend = RVCN_BACKEND_METAL;
  c.synth_path = c.hubert_path = "none";
  c.chunk_sec = 0.5;
  c.context_sec = 1.0;
  c.in_sample_rate = c.out_sample_rate = rate;
  rvcn_stream* s = nullptr;
  if (rvcn_stream_create(&c, &s) != RVCN_OK) std::printf("create: %s\n", rvcn_last_error(nullptr));
  rvcn_noise_config nz;
  rvcn_noise_config_init(&nz);
  nz.gate = 1;
  nz.gate_db = -30.f;
  rvcn_stream_set_noise(s, &nz);
  rvcn_stream_set_gate_keep(s, 0.15);
  return s;
}

// One word between two silences that are not quite silent, then a piece that does not fill a chunk.
std::vector<float> play(rvcn_stream* s, int rate) {
  std::vector<float> out, buf(size_t(rate) * 4);
  for (float level : {0.001f, 0.001f, 0.5f, 0.5f, 0.001f, 0.5f, 0.3f}) {
    std::vector<float> in(size_t(rate / (level == 0.3f ? 3 : 2)));
    for (size_t i = 0; i < in.size(); ++i) in[i] = level * (0.6f + 0.4f * float((i * 7919) % 1009) / 1009.f);
    int32_t got = 0;
    if (rvcn_stream_process(s, in.data(), int32_t(in.size()), buf.data(), int32_t(buf.size()), &got) != RVCN_OK) return {};
    out.insert(out.end(), buf.begin(), buf.begin() + got);
  }
  return out;
}

}  // namespace

extern "C" int rvcn_metal_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char*, size_t) {
  g_window.assign(size_t(p->window_samples), 0.f);
  g_out = p->block_samples + 960;  // chunk + crossfade (50 ms) + sola (10 ms)
  out->self = &g_out;
  out->sample_rate = 16000;
  out->samples_per_frame = 160;
  out->out_samples = g_out;
  out->n_speakers = 1;
  out->process_window = echo;
  out->reset = reset;
  out->resume = nothing;
  return RVCN_OK;
}

int main() {
  for (int rate : {16000, 48000}) {
    std::printf("%d Hz\n", rate);
    rvcn_stream* s = stream(rate);
    play(s, rate);
    rvcn_stream_reset(s);  // compared with this: only a new stream starts with the gate held open
    const std::vector<float> first = play(s, rate);
    line("the audio is there before", holds(s->win) && holds(s->blk) && holds(s->conv) && holds(s->oq) && holds(s->prev_win) && holds(s->model_out) && holds(s->carry) && holds(g_window) && holds(g_used));
    g_resets = 0;
    line("clearing works", rvcn_stream_clear_audio(s) == RVCN_OK && g_resets == 2);
    line("the backend was given silence", !holds(g_window));
    line("nothing of the windows before went into it", !holds(g_used) && !holds(g_history));
    line("the same input gives the same output as after a reset", !first.empty() && play(s, rate) == first);
    rvcn_stream_clear_audio(s);
    line("the converters have only silence, also behind the end of their history", s->rs_in.silent() && s->rs_out.silent());
    bool all = true;
    for (std::vector<float>* v : {&s->win, &s->blk, &s->conv, &s->oq, &s->prev_win, &s->model_out, &s->carry, &s->tmp16}) all &= rvcn::all_silent(*v);
    line("no buffer of the stream holds audio", all);
    rvcn_stream_destroy(s);

    for (bool* fail : {&g_fail, &g_fail_reset}) {
      const bool resets = fail == &g_fail_reset;
      s = stream(rate);
      play(s, rate);
      *fail = true;
      line(resets ? "a failure of the reset is reported" : "a failure of the backend is reported",
           rvcn_stream_clear_audio(s) == RVCN_ERR_RUNTIME && std::string(rvcn_last_error(nullptr)) == (resets ? "the reset failed" : "the converter failed"));
      *fail = false;
      all = s->rs_in.silent() && s->rs_out.silent();
      for (std::vector<float>* v : {&s->win, &s->blk, &s->conv, &s->oq, &s->prev_win, &s->model_out, &s->carry, &s->tmp16}) all &= rvcn::all_silent(*v);
      line("the buffers of the stream are empty all the same", all);
      rvcn_stream_destroy(s);
    }
  }
  rvcn::IndexMixer mixer;
  mixer.prepare(100, 50, 0);
  auto* hits = const_cast<rvcn::FeatureIndex::Hit*>(mixer.last_hits());
  for (int i = 0; i < mixer.queries(); ++i)
    for (int k = 0; k < rvcn::FeatureIndex::K; ++k) hits[i].dist[k] = 1.f, hits[i].vec[k] = g_window.data(), hits[i].id[k] = 7;
  mixer.clear_audio();
  bool none = mixer.queries() > 0;
  for (int i = 0; i < mixer.queries(); ++i)
    for (int k = 0; k < rvcn::FeatureIndex::K; ++k) none &= hits[i].dist[k] == 0.f && !hits[i].vec[k] && hits[i].id[k] == -1;
  line("the hits of the index search are forgotten", none);
  line("no stream: an error, no crash", rvcn_stream_clear_audio(nullptr) == RVCN_ERR_ARG);
  std::printf("%d failed\n", g_failed);
  return g_failed;
}
