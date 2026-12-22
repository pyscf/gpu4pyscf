#pragma once
// Drop-in replacement for <cuComplex.h> when building with SYCL.
#include "sycl_device.hpp"

// CUDA cuDoubleComplex stand-in. No SYCL analogue exists; this POD matches
// cuDoubleComplex's memory layout (two doubles) so device-pointer
// reinterpretation from Python callers is unaffected. A real struct with
// real members, so `.x`/`.y` access and brace-init need no further changes.
struct alignas(16) cuDoubleComplex { double x, y; };
