/**
 * @file tinyexr_impl.cc
 * @brief Implementation file for tinyexr
 */

#if defined(HAVE_CONFIG_H)
#include "config.h"
#endif

// zlib
#if defined(HAVE_ZLIB)
#define TINYEXR_USE_MINIZ 0
#include <zlib.h>
#else
#define TINYEXR_USE_MINIZ 1
#endif

#ifndef HAVE_STRNLEN
#include <cstring>
#include <iostream>

inline size_t strnlen(const char *s, size_t maxlen)
{
  const char *p=(const char *) memchr(s,0,maxlen);
  return p ? p-s : maxlen;
}
#endif

#define TINYEXR_USE_THREAD 0

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif

#define TINYEXR_IMPLEMENTATION
#include <tinyexr.h>

#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
