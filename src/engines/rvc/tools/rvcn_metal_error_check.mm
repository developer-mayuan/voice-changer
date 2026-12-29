// rvc-native: what the Metal backend does when a run fails (metal/mps_backend.hpp).
//   rvcn_metal_error_check
// The two run methods of MPSGraphExecutable are replaced, so nothing is executed on the GPU and no real fault is needed.
// The failures are made up: one that is reported to the completion handler, and ones that leave the result unwritten
// without any error.  How a real GPU fault looks to the caller is not checked here.
#import <objc/runtime.h>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>
#include "rvcn/dml/ir.hpp"
#include "rvcn/metal/mps_backend.hpp"

using namespace rvcn;
using Results = NSArray<MPSGraphTensorData*>*;

static NSError* g_error = nil;       // what the framework reports
static NSUInteger g_unwritten = 0;   // values at the end of the result that the run leaves as they were
static int64_t g_delay_ms = 0;       // time until the completion handler is called
static bool g_handler_done = false;
static Results g_own = nil;          // the result when the caller gives no memory for it
static constexpr float kValue = 0.5f;

static Results made_up_run(Results results) {
  Results out = results ? results : g_own;
  MPSNDArray* a = [out[0] mpsndarray];
  std::vector<float> v(size_t([out[0] shape][1].intValue) * [out[0] shape][3].intValue);
  [a readBytes:v.data() strideBytes:nil];
  for (size_t i = 0; i + g_unwritten < v.size(); ++i) v[i] = kValue;
  [a writeBytes:v.data() strideBytes:nil];
  return out;
}

static void replace_run_methods() {
  Class c = [MPSGraphExecutable class];
  id sync = ^Results(id, id, id, Results results, id) { return made_up_run(results); };
  id async = ^Results(id, id, id, Results results, MPSGraphExecutableExecutionDescriptor* ed) {
    MPSGraphExecutableCompletionHandler done = ed.completionHandler;
    Results out = made_up_run(results);
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, g_delay_ms * int64_t(NSEC_PER_MSEC)), dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
      g_handler_done = true;
      done(out, g_error);
    });
    return out;
  };
  method_setImplementation(class_getInstanceMethod(c, @selector(runWithMTLCommandQueue:inputsArray:resultsArray:executionDescriptor:)),
                           imp_implementationWithBlock(sync));
  method_setImplementation(class_getInstanceMethod(c, @selector(runAsyncWithMTLCommandQueue:inputsArray:resultsArray:executionDescriptor:)),
                           imp_implementationWithBlock(async));
}

static std::string error_of(metal::Engine& e, bool async) {
  try {
    if (async) {
      e.run_async();
      e.wait();
    } else {
      e.run();
    }
  } catch (const std::exception& ex) {
    return ex.what();
  }
  return "";
}

int main() {
  @autoreleasepool {
    try {
      metal::Context cx;
      dml::Graph g;
      const std::vector<float> w(8 * 8 * 3, 0.1f);
      g.output(g.conv(g.input({1, 8, 1, 16}), g.constant(w.data(), {8, 8, 1, 3}), nullptr, 1, 1, 1, 1));
      auto engine = std::make_unique<metal::Engine>(cx, g, metal::Options{}, "check");
      const NSUInteger n = engine->out_elems;
      NSData* zeros = [NSMutableData dataWithLength:n * 4];
      g_own = @[ [[MPSGraphTensorData alloc] initWithDevice:cx.gdev data:zeros shape:@[ @1, @8, @1, @16 ] dataType:MPSDataTypeFloat32] ];
      NSError* fault = [NSError errorWithDomain:@"check" code:1 userInfo:@{NSLocalizedDescriptionKey : @"made-up GPU fault"}];
      replace_run_methods();

      int fails = 0;
      auto check = [&](const std::string& name, bool ok) {
        fails += !ok;
        std::printf("error-check %-62s %s\n", name.c_str(), ok ? "ok" : "FAIL");
      };
      for (bool async : {false, true}) {
        const std::string way = async ? "run_async + wait: " : "run: ";
        auto good = [&] { return error_of(*engine, async).empty() && engine->out_host()[0] == kValue && engine->out_host()[n - 1] == kValue; };
        check(way + "a good run gives its result", good());
        g_error = fault;
        check(way + "a reported failure throws, with the reason", error_of(*engine, async).find("made-up GPU fault") != std::string::npos);
        g_error = nil;
        check(way + "the next good run works", good());
        g_unwritten = n;
        check(way + "a failure without an error throws", !error_of(*engine, async).empty());
        g_unwritten = 1;
        check(way + "a result that is not complete throws", !error_of(*engine, async).empty());
        g_unwritten = 0;
        check(way + "the next good run works again", good());
      }
      g_delay_ms = 100;
      g_handler_done = false;
      engine->run_async();
      engine.reset();
      check("the end waits for a run that was started", g_handler_done);
      std::printf("error-check: %d failure(s)\n", fails);
      return fails ? 1 : 0;
    } catch (const std::exception& e) {
      std::fprintf(stderr, "error: %s\n", e.what());
      return 1;
    }
  }
}
