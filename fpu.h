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

// Sets whether FPU exceptions trap for the lifetime of the object, then
// restores the previous trap state.  Use fpu_scope(false) around calls into
// third-party code (GLFW, the graphics driver), which can raise these without
// checking.  The first trapped exception becomes a runtime error here, so one
// raised inside such a call ends the run (#667).  The object must be named: a
// temporary is destroyed immediately.  Opening one with true traps all three
// exceptions; nothing in Asymptote ever enables just a subset.
class fpu_scope {
#ifdef HAVE_FEENABLEEXCEPT
  int saved;
public:
  // Read the mask separately rather than relying on what fedisableexcept()
  // returns, so every exception enabled on entry is restored on exit.
  explicit fpu_scope(bool trap) : saved(fegetexcept()) {
    fedisableexcept(fpu_exceptions());
    if(trap) {
      feclearexcept(fpu_exceptions()); // Don't trap on stale exceptions.
      fpu_trap(true);
    }
  }
  ~fpu_scope() {
    feclearexcept(fpu_exceptions());
    fpu_trap(false);
    if(saved > 0) feenableexcept(saved);
  }
#elif defined(_WIN32)
  unsigned int saved;
public:
  explicit fpu_scope(bool trap) : saved(0) {
    _controlfp_s(&saved,0,0);
    if(trap) _clearfp(); // Don't trap on stale exceptions.
    fpu_trap(trap);
  }
  ~fpu_scope() {
    unsigned int mask=_EM_INVALID | _EM_ZERODIVIDE | _EM_OVERFLOW;
    unsigned int current=0;
    _clearfp();
    _controlfp_s(&current,saved & mask,mask);
  }
#else
public:
  explicit fpu_scope(bool) {}
#endif
  fpu_scope(const fpu_scope&)=delete;
  fpu_scope& operator=(const fpu_scope&)=delete;
};

#endif
