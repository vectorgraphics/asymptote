#ifndef FPU_H
#define FPU_H

#ifdef __GNU_VISIBLE
#undef __GNU_VISIBLE
#define __GNU_VISIBLE 1
#endif

#include "common.h"

#ifdef HAVE_FEENABLEEXCEPT
#include <fenv.h>

inline int fpu_exceptions() {
  int excepts=0;
#ifdef FE_INVALID
  excepts |= FE_INVALID;
#endif
#ifdef FE_DIVBYZERO
  excepts |= FE_DIVBYZERO;
#endif
#ifdef FE_OVERFLOW
  excepts |= FE_OVERFLOW;
#endif
  return excepts;
}

inline void fpu_trap(bool trap=true)
{
  // Conditionally trap FPU exceptions on NaN, zero divide and overflow.
  if(trap) feenableexcept(fpu_exceptions());
  else fedisableexcept(fpu_exceptions());
}

#elif defined(_WIN32)
inline void fpu_trap(bool trap = true)
{
  unsigned int mask = _EM_INVALID | _EM_ZERODIVIDE | _EM_OVERFLOW;
  unsigned int current_word = 0;
  _controlfp_s(&current_word, trap ? 0 : mask, mask);
}

#else
inline void fpu_trap(bool=true) {}
#endif

// Masks FPU exceptions for the lifetime of the object, then restores the
// previous trap state.  Use around calls into third-party libraries (GLFW,
// libdecor/GTK, librsvg/libxml2, Mesa) that compute NaN or infinity on
// purpose, e.g. libxml2's xmlXPathInit() evaluates 0.0/0.0.
class fpu_mask {
#ifdef HAVE_FEENABLEEXCEPT
  int saved;
public:
  fpu_mask() : saved(fedisableexcept(fpu_exceptions())) {}
  ~fpu_mask() {
    feclearexcept(fpu_exceptions());
    if(saved > 0) feenableexcept(saved);
  }
#elif defined(_WIN32)
  unsigned int saved;
public:
  fpu_mask() : saved(0) {
    _controlfp_s(&saved,0,0);
    fpu_trap(false);
  }
  ~fpu_mask() {
    unsigned int mask=_EM_INVALID | _EM_ZERODIVIDE | _EM_OVERFLOW;
    unsigned int current=0;
    _clearfp();
    _controlfp_s(&current,saved & mask,mask);
  }
#else
public:
  fpu_mask() {}
#endif
  fpu_mask(const fpu_mask&)=delete;
  fpu_mask& operator=(const fpu_mask&)=delete;
};

#endif
