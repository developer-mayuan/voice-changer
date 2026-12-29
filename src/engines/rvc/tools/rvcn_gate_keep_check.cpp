// rvc-native: check of rvcn_stream_set_gate_keep (the end of the closed chunk before is played when the noise gate opens).
//   rvcn_gate_keep_check
// Needs no model: the backend here returns the end of its window unchanged, so the output has to be the input, sample by
// sample.  It takes the place of the Metal backend: src/rvcn_stream.cpp is compiled with RVCN_WITH_METAL for this check.
// Exit code: the number of failed lines.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rvcn/backend_iface.h"
#include "rvcn/rvcn.h"

namespace {

int g_window = 0, g_out = 0, g_calls = 0, g_fail_at = -1;

int echo(void*, const float* window, float* out, double* times, char* err, size_t errn) {
  if (++g_calls == g_fail_at) {
    std::snprintf(err, errn, "the converter failed");
    return RVCN_ERR_RUNTIME;
  }
  std::memcpy(out, window + (g_window - g_out), sizeof(float) * size_t(g_out));
  times[0] = 1, times[1] = 2, times[2] = 3, times[3] = 0;
  return RVCN_OK;
}
int nothing(void*, char*, size_t) { return RVCN_OK; }

int g_failed = 0;
void line(const char* what, bool ok) {
  std::printf("%-88s %s\n", what, ok ? "ok" : "FAIL");
  g_failed += !ok;
}

uint32_t g_rng = 1;
std::vector<float> noise(size_t n, float level) {  // uniform, RMS = level
  std::vector<float> x(n);
  for (float& v : x) {
    g_rng = g_rng * 1664525u + 1013904223u;
    v = level * 1.7320508f * (float(g_rng >> 8) / 8388608.f - 1.f);
  }
  return x;
}
void add(std::vector<float>& to, const std::vector<float>& x) { to.insert(to.end(), x.begin(), x.end()); }

struct Run {
  std::vector<float> out;
  std::vector<size_t> after;  // samples out after each call
  bool room = true;           // rvcn_stream_output_bound was always enough
  std::vector<double> synth;  // time of the voice model after each call, as reported
  int rc = RVCN_OK;
};

// One stream over `in`; per_call input samples at a time.  keep < 0: rvcn_stream_set_gate_keep is not called.
Run run(const std::vector<float>& in, double chunk_sec, double keep, size_t per_call, int rate = 16000, bool level = false, bool flush = false) {
  Run r;
  rvcn_stream_config c;
  rvcn_stream_config_init(&c);
  c.backend = RVCN_BACKEND_METAL;
  c.synth_path = c.hubert_path = "none";
  c.chunk_sec = chunk_sec;
  c.context_sec = 1.0;
  c.in_sample_rate = c.out_sample_rate = rate;
  rvcn_stream* s = nullptr;
  r.rc = rvcn_stream_create(&c, &s);
  if (r.rc != RVCN_OK) {
    std::printf("create: %s\n", rvcn_last_error(nullptr));
    return r;
  }
  rvcn_noise_config nz;
  rvcn_noise_config_init(&nz);
  nz.gate = 1;
  nz.gate_db = -30.f;
  nz.level_match = level;
  r.rc = rvcn_stream_set_noise(s, &nz);
  if (r.rc == RVCN_OK && keep >= 0) r.rc = rvcn_stream_set_gate_keep(s, keep);
  std::vector<float> buf;
  for (size_t at = 0; at < in.size() && r.rc == RVCN_OK; at += per_call) {
    const size_t n = std::min(per_call, in.size() - at);
    buf.resize(size_t(rvcn_stream_output_bound(s, int64_t(n))) + 1);
    int32_t got = 0;
    r.rc = rvcn_stream_process(s, in.data() + at, int32_t(n), buf.data(), int32_t(buf.size()), &got);
    r.out.insert(r.out.end(), buf.begin(), buf.begin() + got);
    r.after.push_back(r.out.size());
    rvcn_times t;
    rvcn_stream_get_times(s, &t);
    r.synth.push_back(t.synth_ms);
    r.room &= size_t(got) < buf.size();  // one more than the bound was offered: it must stay free
  }
  if (flush && r.rc == RVCN_OK) {
    buf.assign(1 << 18, 0.f);
    int32_t got = 0;
    r.rc = rvcn_stream_flush(s, buf.data(), int32_t(buf.size()), &got);
    r.out.insert(r.out.end(), buf.begin(), buf.begin() + got);
  }
  rvcn_stream_destroy(s);
  return r;
}

// out[at .. at+n) is in[from .. from+n)
bool same(const std::vector<float>& out, size_t at, const std::vector<float>& in, size_t from, size_t n) {
  if (at + n > out.size() || from + n > in.size()) return false;
  for (size_t i = 0; i < n; ++i)
    if (std::fabs(out[at + i] - in[from + i]) > 1e-5f) return false;
  return true;
}
bool silent(const std::vector<float>& out, size_t at, size_t n) {
  if (at + n > out.size()) return false;
  return std::all_of(out.begin() + long(at), out.begin() + long(at + n), [](float v) { return v == 0.f; });
}
size_t most_extra(const Run& with, const Run& without) {
  size_t most = 0;
  for (size_t i = 0; i < with.after.size(); ++i) most = std::max(most, with.after[i] - std::min(with.after[i], without.after[i]));
  return most;
}

}  // namespace

extern "C" int rvcn_metal_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char*, size_t) {
  g_window = p->window_samples;
  g_out = p->block_samples + 960;  // chunk + crossfade (50 ms) + sola (10 ms)
  g_calls = 0;
  out->self = &g_calls;
  out->sample_rate = 16000;
  out->samples_per_frame = 160;
  out->out_samples = g_out;
  out->n_speakers = 1;
  out->process_window = echo;
  out->reset = nothing;
  out->resume = nothing;
  return RVCN_OK;
}

int main() {
  // chunks of 0.5 s: 3 quiet, 1 quiet whose last 130 ms are the soft start of a word, 2 loud, 6 quiet; and once more
  const size_t B = 8000, D = 960, K = 2400, F = 800;  // chunk, delay, kept, fade
  // (the gate starts open for one chunk, so the silence before the first word begins after that chunk and its fade)
  const size_t S = B + F, N = 3 * B - F;
  std::vector<float> in;
  for (int k = 0; k < 2; ++k) {
    add(in, noise(3 * B, 0.001f));
    add(in, noise(B - 2080, 0.001f));
    add(in, noise(2080, 0.01f));
    add(in, noise(2 * B, 0.2f));
    add(in, noise(6 * B, 0.001f));
  }
  const Run plain = run(in, 0.5, -1, B), off = run(in, 0.5, 0, B), on = run(in, 0.5, 0.15, B);
  line("0 s is the same as never calling it, bit for bit", plain.rc == RVCN_OK && off.rc == RVCN_OK && plain.out == off.out && plain.out.size() == in.size());
  line("without it the soft start is lost", silent(plain.out, S, N) && same(plain.out, 4 * B + F, in, 4 * B - D + F, 2 * B));
  line("nothing comes out before the kept part", on.rc == RVCN_OK && silent(on.out, S, N));
  line("the soft start is there, and it joins the word without a gap or a jump", same(on.out, 4 * B + F, in, 4 * B - D - K + F, K - F + 2 * B));
  line("the kept part starts with a fade", std::fabs(on.out[4 * B]) < 1e-4f && std::fabs(on.out[4 * B + F / 2]) <= std::fabs(in[4 * B - D - K + F / 2]));
  line("the end of the word is whole: the open chunk after it and the fade are not cut", same(on.out, 4 * B + F, in, 4 * B - D - K + F, K - F + 3 * B));
  const size_t closed = 7;  // chunks until the first closed one after the word
  line("the output is 0.15 s longer while the gate is open", on.after[closed - 1] == plain.after[closed - 1] + K);
  line("the next silence takes it back", on.after[closed] == plain.after[closed] && on.out.size() == in.size());
  line("the second word is where it is without it, and has its start too", same(on.out, 16 * B + F, in, 16 * B - D - K + F, K - F + 3 * B));

  // the chunk after the quiet ones opens the gate (the fifth), the next one doesn't
  line("the reported times of the chunk that opens the gate cover both conversions", on.synth[4] == 6 && on.synth[5] == 3 && plain.synth[4] == 3);

  const Run brief = run(in, 0.5, 0.01, B);
  const size_t k = 160;  // kept: shorter than the fade
  line("a kept part shorter than the fade reaches full level before the word goes on",
       brief.rc == RVCN_OK && std::fabs(brief.out[4 * B]) < 1e-4f && std::fabs(brief.out[4 * B + k - 1] - in[4 * B - D - 1]) <= 0.01f * std::fabs(in[4 * B - D - 1]) &&
           same(brief.out, 4 * B + k, in, 4 * B - D, 2 * B));

  const Run matched = run(in, 0.5, 0.15, B, 16000, true);
  line("with level match", matched.rc == RVCN_OK && same(matched.out, 4 * B + F, in, 4 * B - D - K + F, K - F + 2 * B));

  std::vector<float> many;
  for (int k = 0; k < 40; ++k) {
    add(many, noise(2 * B, 0.001f));
    add(many, noise(B, 0.2f));
  }
  add(many, noise(4 * B, 0.001f));
  Run a = run(many, 0.5, -1, B), b = run(many, 0.5, 0.15, B);
  line("40 words in a row: never more than 0.15 s longer, and the same length at the end", most_extra(b, a) == K && a.out.size() == b.out.size());

  std::vector<float> choppy;  // chunks of 0.08 s: much less silence than kept audio between the words
  for (int k = 0; k < 40; ++k) {
    add(choppy, noise(5 * 1280, 0.001f));
    add(choppy, noise(1280, 0.2f));
  }
  add(choppy, noise(20 * 1280, 0.001f));
  a = run(choppy, 0.08, -1, 1280), b = run(choppy, 0.08, 0.15, 1280);
  line("short chunks and short pauses: never more than 0.15 s longer, and the same length at the end",
       b.rc == RVCN_OK && most_extra(b, a) > 0 && most_extra(b, a) <= K && a.out.size() == b.out.size());

  std::vector<float> in48;
  for (float v : in) in48.insert(in48.end(), 3, v);
  bool room = true, equal = true;
  const Run whole = run(in48, 0.5, 0.15, in48.size(), 48000);
  for (size_t per : {size_t(97), size_t(24000), size_t(50021)}) {
    const Run part = run(in48, 0.5, 0.15, per, 48000);
    room &= part.room;
    equal &= part.rc == RVCN_OK && part.out == whole.out;
  }
  line("48 kHz, input in pieces of any length: the same output, and rvcn_stream_output_bound is enough", equal && room && whole.room);

  const std::vector<float> cut(in.begin(), in.begin() + long(6 * B));  // ends with the word
  const Run ended = run(cut, 0.5, 0.15, B, 16000, false, true);
  line("flush gives the whole word although the output is longer", ended.rc == RVCN_OK && same(ended.out, 4 * B + F, in, 4 * B - D - K + F, K - F + 2 * B + D));

  g_fail_at = 2;  // the first conversion is the chunk the gate starts open for, the second the kept part, the third the chunk that opens the gate
  const Run broken = run(in, 0.5, 0.15, B);
  line("a failure while the kept part is converted is reported",
       broken.rc == RVCN_ERR_RUNTIME && g_calls == 2 && broken.after.size() == 5 && broken.out.size() == 4 * B);
  g_fail_at = -1;
  line("lengths outside 0..0.5 s or between two steps of 0.01 s are refused",
       run(in, 0.5, 0.51, B).rc == RVCN_ERR_ARG && run(in, 0.5, 0.155, B).rc == RVCN_ERR_ARG);
  std::printf("%d failed\n", g_failed);
  return g_failed;
}
