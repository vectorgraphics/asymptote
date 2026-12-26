/*****
 * glrender.cc
 * John Bowman, Orest Shardt, and Supakorn "Jamie" Rassameemasmuang
 * Render 3D Bezier paths and surfaces.
 *****/

#include <stdlib.h>
#include <fstream>
#include <cstring>
#include <cmath>
#include <chrono>
#include <thread>
#include <functional>
#include <algorithm>

#if !defined(_WIN32)
#include <sys/time.h>
#include <unistd.h>
#endif

#include "common.h"
#include "locate.h"
#include "seconds.h"
#include "statistics.h"
#include "exithandlers.h"

#ifdef HAVE_GL
#include "glrender.h"
#include "tile.h"
#include "shaders.h"
#include "GLTextures.h"
#include "EXRFiles.h"

#include <GLFW/glfw3.h>

#include "picture.h"
#include "bezierpatch.h"
#include "bbox3.h"
#include "drawimage.h"
#include "interact.h"
#include "fpu.h"
#include "renderBase.h"

extern uint32_t CLZ(uint32_t a);

const string SHADERS="shaders/GL/";

using settings::locateFile;
using utils::stopWatch;

using namespace settings;
using namespace glm;

namespace camp {

// Note: getProjViewMat(), getViewMat(), and getNormMat() are defined in
// vkrender.cc to avoid multiple definition errors when both renderers are compiled.

// IBL texture objects (defined in initIBL())
camp::GLTexture2<float,GL_FLOAT> iblbrdfTex;
camp::GLTexture2<float,GL_FLOAT> irradianceTex;
camp::GLTexture3<float,GL_FLOAT> reflTexturesTex;

// Small placeholder textures bound to the IBL samplers when IBL is off, so
// the samplers always reference valid images (mirrors the Vulkan
// placeholder descriptors). Defined in initPlaceholderTextures().
camp::GLTexture2<float,GL_FLOAT> placeholderIrradianceTex;
camp::GLTexture2<float,GL_FLOAT> placeholderBRDFTex;
camp::GLTexture3<float,GL_FLOAT> placeholderReflTex;
bool placeholderTexturesInitialized=false;

// GLFW window globals - kept in camp namespace for type compatibility
string Action;

using utils::statistics;
statistics S;

camp::GLTexture2<float,GL_FLOAT> fromEXR(string const& EXRFile, camp::GLTexturesFmt const& fmt, GLint const& textureNumber)
{
  IEXRFile fil(EXRFile);
  return camp::GLTexture2<float,GL_FLOAT> {fil.getData(),fil.size(),textureNumber,fmt};
}

camp::GLTexture3<float,GL_FLOAT> fromEXR3(
  mem::vector<string> const& EXRFiles, camp::GLTexturesFmt const& fmt, GLint const& textureNumber)
{
  // 3d reflectance textures
  std::vector<float> data;
  size_t count=EXRFiles.size();
  int wi=0, ht=0;

  for(string const& EXRFile : EXRFiles) {
    IEXRFile fil3(EXRFile);
    std::tie(wi,ht)=fil3.size();
    size_t imSize=4*wi*ht;
    std::copy(fil3.getData(),fil3.getData()+imSize,std::back_inserter(data));
  }

  return camp::GLTexture3<float,GL_FLOAT> {
          data.data(),
          std::tuple<int,int,int>(wi,ht,static_cast<int>(count)),textureNumber,
          fmt
  };
}

// Release IBL textures before process exit.  In threaded mode, exit() is
// called from the asymain thread, but the GL context was created on the main
// thread (running glrenderWrapper).  C atexit handlers run before static
// destructors, so this zeroes out texture IDs to prevent AGLTexture
// destructors from calling glDeleteTextures on the wrong thread.
static void cleanupIBL()
{
  iblbrdfTex.release();
  irradianceTex.release();
  reflTexturesTex.release();
  placeholderIrradianceTex.release();
  placeholderBRDFTex.release();
  placeholderReflTex.release();
}

// Returns false if IBL images are not available (caller should set ibl=false).
bool initIBL()
{
  camp::GLTexturesFmt fmt;
  fmt.internalFmt=GL_RGB16F;
  string imageDir=camp::ensureIBLDir();
  if(imageDir.empty())
    return false;
  string imagePath=imageDir+getSetting<string>("image")+"/";
  irradianceTex=fromEXR(imagePath+"diffuse.exr",fmt,1);

  camp::GLTexturesFmt fmtRefl;
  fmtRefl.internalFmt=GL_RG16F;
  iblbrdfTex=fromEXR(imageDir+"refl.exr",fmtRefl,2);

  camp::GLTexturesFmt fmt3;
  fmt3.internalFmt=GL_RGB16F;
  fmt3.wrapS=GL_REPEAT;
  fmt3.wrapR=GL_CLAMP_TO_EDGE;
  fmt3.wrapT=GL_CLAMP_TO_EDGE;

  mem::vector<string> files;
  mem::string prefix=imagePath+"refl";
  for(unsigned int i=0; i <= 10; ++i) {
    mem::stringstream mss;
    mss << prefix << i << ".exr";
    files.emplace_back(mss.str());
  }
  reflTexturesTex=fromEXR3(files,fmt3,3);
  return true;
}

void initPlaceholderTextures()
{
  if(placeholderTexturesInitialized)
    return;
  // 1x1 black textures; their contents are never read, because the samplers
  // are only sampled when IBL is on, in which case the real environment
  // images are bound instead
  float const black[3]={0,0,0};
  camp::GLTexturesFmt fmt;
  fmt.format=GL_RGB;
  fmt.internalFmt=GL_RGB16F;
  placeholderIrradianceTex=
    camp::GLTexture2<float,GL_FLOAT>{black,{1,1},4,fmt};
  placeholderBRDFTex=
    camp::GLTexture2<float,GL_FLOAT>{black,{1,1},5,fmt};
  placeholderReflTex=
    camp::GLTexture3<float,GL_FLOAT>{black,std::tuple<int,int,int>(1,1,1),6,fmt};
  placeholderTexturesInitialized=true;

  // Register cleanup to prevent glDeleteTextures on the wrong thread at
  // exit (see cleanupIBL).  This runs for every scene, with or without IBL:
  // the placeholder textures above are created unconditionally, so the
  // registration must not depend on initIBL() (lazy IBL loading).
  atexit(cleanupIBL);
}

void AsyGLRender::updateIBL()
{
  // IBL is a runtime uniform, so enabling/disabling it needs no shader
  // recompilation. Loading a new environment image (e.g. a new V3D scene
  // that names one, or cycling back to normal mode) only requires fresh
  // textures.
  if(!ibl)
    return;

  string image=settings::getSetting<string>("image");
  if(image == iblImageName)
    return;

  if (!initIBL()) {
    ibl=false;
    initPlaceholderTextures();
    return;
  }
  iblImageName=image;
}

void *glrenderWrapper(void *a);

void noShaders()
{
  cerr << "GLSL shaders not found." << endl;
  exit(-1);
}

void AsyGLRender::initComputeShaders()
{
  string sum1=locateFile(SHADERS+"sum1.glsl");
  string sum2=locateFile(SHADERS+"sum2.glsl");
  string sum3=locateFile(SHADERS+"sum3.glsl");

  if(sum1.empty() || sum2.empty() || sum3.empty())
    noShaders();

  std::vector<ShaderfileModePair> shaders(1);
  std::vector<std::string> shaderParams;

  shaders[0]=ShaderfileModePair(sum1.c_str(),GL_COMPUTE_SHADER);
  ostringstream s,s2;
  s << "LOCALSIZE " << localSize << "u" << endl;
  shaderParams.push_back(s.str().c_str());
  s2 << "BLOCKSIZE " << blockSize << "u" << endl;
  shaderParams.push_back(s2.str().c_str());
  GLuint rc=compileAndLinkShader(shaders,shaderParams,true,true,false);
  if(rc == 0) {
    GPUindexing=false; // Compute shaders are unavailable.
    if(settings::verbose > 2)
      cout << "No compute shader support" << endl;
  } else {
//    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT,0,&maxgroups);
//    maxgroups=min(1024,maxgroups/(GLint) (localSize*blockSize));
    sum1Shader=rc;

    shaders[0]=ShaderfileModePair(sum2.c_str(),GL_COMPUTE_SHADER);
    sum2Shader=compileAndLinkShader(shaders,shaderParams,true,true);

    shaders[0]=ShaderfileModePair(sum3.c_str(),GL_COMPUTE_SHADER);
    sum3Shader=compileAndLinkShader(shaders,shaderParams,true,true);
  }
}

void AsyGLRender::initBlendShader()
{
  string screen=locateFile(SHADERS+"screen.glsl");
  string blend=locateFile(SHADERS+"blend.glsl");

  if(screen.empty() || blend.empty())
    noShaders();

  // Two pre-compiled variants (small/big ARRAYSIZE); the blend pass switches
  // between them at runtime (see switchBlendPipeline in renderBase).
  auto const build=[&](std::uint32_t size)->GLint {
    std::vector<ShaderfileModePair> shaders(2);
    std::vector<std::string> shaderParams;

    ostringstream s;
    s << "ARRAYSIZE " << size << "u" << endl;
    shaderParams.push_back(s.str().c_str());
    if(GPUindexing)
      shaderParams.push_back("GPUINDEXING");
    if(GPUcompress)
      shaderParams.push_back("GPUCOMPRESS");
    // The blend pass reads the captured opaque base from the capture texture
    // when capture is on; otherwise every opaque fragment is in the lists and
    // there is no separate base to read.
    if(capture)
      shaderParams.push_back("OPAQUECAPTURE");
    shaders[0]=ShaderfileModePair(screen.c_str(),GL_VERTEX_SHADER);
    shaders[1]=ShaderfileModePair(blend.c_str(),GL_FRAGMENT_SHADER);
    return compileAndLinkShader(shaders,shaderParams,ssbo);
  };
  blendShader=build(blendSmallSize);
  blendShaderBig=build(blendBigSize);
}

void AsyGLRender::setBuffers()
{
  glGenVertexArrays(1,&vao);
  // Bind VAO once and leave it bound for all subsequent draw operations
  glBindVertexArray(vao);

  materialData.renderCount=0;
  colorData.renderCount=0;
  triangleData.renderCount=0;
  transparentData.renderCount=0;

  // Create materials uniform buffer
  glGenBuffers(1, &materialsBuffer);

#ifdef HAVE_SSBO
  glGenBuffers(1, &offsetBuffer);
  if(GPUindexing)
    glGenBuffers(1, &globalSumBuffer);
  glGenBuffers(1, &feedbackBuffer);
  glGenBuffers(1, &countBuffer);
  if(GPUcompress) {
    glGenBuffers(1, &indexBuffer);
    glGenBuffers(1, &elementsBuffer);
  }
  glGenBuffers(1, &fragmentBuffer);
  glGenBuffers(1, &depthBuffer);
#endif
}

// Ask the driver once whether it can give us a renderable float color
// attachment at all. The blend pass composites over this base, so an 8-bit
// attachment would band; rather than parse the extension string, probe a 1x1
// framebuffer with each candidate and keep the first that is complete. The
// probe is size-independent so that it can run before the shaders are compiled
// -- the capture variant is baked into them, so by then the answer is no longer
// negotiable.
void AsyGLRender::probeCaptureFormat()
{
  // Both outcomes are remembered, so this runs at most once per session: a
  // positive one by captureColorFmt being set, a negative one by
  // capturePossible. initShaders() runs again whenever the baked-in light or
  // material counts grow, and re-probing would repeat the framebuffer round
  // trip and the diagnostic for an answer that cannot have changed.
  if(captureColorFmt || !capturePossible)
    return;

  struct CaptureFormat
  {
    GLenum internalFmt;
    GLenum format;
    GLenum type;
  };

  static CaptureFormat const formats[] = {
    {GL_RGBA32F,GL_RGBA,GL_FLOAT},      // EXT_color_buffer_float or GL 4.3
    {GL_RGBA16F,GL_RGBA,GL_HALF_FLOAT}  // EXT_color_buffer_half_float
  };

  // DEPTH_COMPONENT32F matches Vulkan's D32_SFLOAT capture depth; the integer
  // format is the fallback where float depth is unavailable.
  static GLenum const depthFormats[] = {GL_DEPTH_COMPONENT32F,
                                        GL_DEPTH_COMPONENT24};

  // glTexImage2D and glBindTexture act on the *currently active* texture unit,
  // so put back whatever was bound there afterwards. A sampler reads its
  // texture implicitly at draw time, so a deleted name left on that unit feeds
  // undefined data to capTex (0) and the IBL images (4-6) until something
  // rebinds them. The renderbuffer and framebuffer targets need no such
  // treatment: every consumer there names its object explicitly first.
  // The active unit itself is never changed here.
  GLint savedBinding=0;
  glGetIntegerv(GL_TEXTURE_BINDING_2D,&savedBinding);

  GLuint fbo=0, tex=0, depthRB=0;
  glGenFramebuffers(1,&fbo);
  glGenTextures(1,&tex);
  glGenRenderbuffers(1,&depthRB);
  glBindFramebuffer(GL_FRAMEBUFFER,fbo);

  bool found=false;
  for(size_t f=0; f < sizeof(formats)/sizeof(CaptureFormat) && !found; ++f) {
    for(size_t d=0; d < sizeof(depthFormats)/sizeof(GLenum) && !found; ++d) {
      // Attach before testing: the format change has to take effect on the
      // object that is attached, not on a stale one.
      glBindTexture(GL_TEXTURE_2D,tex);
      glTexImage2D(GL_TEXTURE_2D,0,formats[f].internalFmt,1,1,0,
                   formats[f].format,formats[f].type,NULL);
      glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D,tex,0);
      glBindRenderbuffer(GL_RENDERBUFFER,depthRB);
      glRenderbufferStorage(GL_RENDERBUFFER,depthFormats[d],1,1);
      glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,
                                GL_RENDERBUFFER,depthRB);

      if(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
        captureColorFmt=formats[f].internalFmt;
        captureDepthFmt=depthFormats[d];
        found=true;
      }
    }
  }

  glBindFramebuffer(GL_FRAMEBUFFER,0);
  glDeleteFramebuffers(1,&fbo);
  glDeleteTextures(1,&tex);
  glDeleteRenderbuffers(1,&depthRB);

  // Restore the caller's binding before reporting or returning.
  glBindTexture(GL_TEXTURE_2D,(GLuint)savedBinding);

  if(!found) {
    capturePossible=false;
    if(settings::verbose > 1)
      cout << "No renderable float color attachment; opaque capture is"
           << " unavailable, demoting opaque fragments into the lists instead"
           << endl;
  } else if(settings::verbose > 2) {
    // Report what was chosen and on what driver: an unexplained fallback (or a
    // surprising one) is otherwise impossible to diagnose from a user's log, and
    // the interesting cases -- software rasterisers, GL-over-Vulkan layers -- are
    // exactly the ones we cannot test here.
    cout << "Opaque capture attachment: "
         << (captureColorFmt == GL_RGBA32F ? "RGBA32F" : "RGBA16F") << " color, "
         << (captureDepthFmt == GL_DEPTH_COMPONENT32F ? "DEPTH_COMPONENT32F"
                                                      : "DEPTH_COMPONENT24")
         << " depth on " << (const char*)glGetString(GL_RENDERER) << ", "
         << (const char*)glGetString(GL_VERSION) << endl;
  }
}

// Create the capture attachment pair at the current drawing-buffer size, which
// is also what the transparency storage buffers are sized from.
void AsyGLRender::initCaptureFramebuffer()
{
  if(captureFBO || !captureColorFmt)
    return; // already built, or the probe found no format

  if(Width <= 0 || Height <= 0)
    return;

  glGenFramebuffers(1,&captureFBO);
  glGenTextures(1,&captureTex);
  glGenRenderbuffers(1,&captureDepthRB);

  glBindTexture(GL_TEXTURE_2D,captureTex);
  // NEAREST, clamped, no mips: the capture is a per-pixel table that the blend
  // pass reads with texelFetch, and filtering would mix in a neighbor's base
  // color *and* its depth.
  glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
  glTexImage2D(GL_TEXTURE_2D,0,captureColorFmt,Width,Height,0,
               GL_RGBA,GL_FLOAT,NULL);

  glBindRenderbuffer(GL_RENDERBUFFER,captureDepthRB);
  glRenderbufferStorage(GL_RENDERBUFFER,captureDepthFmt,Width,Height);

  glBindFramebuffer(GL_FRAMEBUFFER,captureFBO);
  // One color attachment, so the default draw buffer (COLOR_ATTACHMENT0) is
  // already where the capture lands; no glDrawBuffers needed.
  glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,
                         GL_TEXTURE_2D,captureTex,0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,
                            GL_RENDERBUFFER,captureDepthRB);

  if(glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
    // The probe said this format works at 1x1; failing here means the driver
    // cannot back it at this size. Say so rather than render into an incomplete
    // framebuffer, which GL reports once and then ignores.
    if(settings::verbose > 1)
      cout << "Opaque capture framebuffer incomplete at " << Width << "x"
           << Height << endl;
    deleteCaptureFramebuffer();
    return;
  }

  glBindFramebuffer(GL_FRAMEBUFFER,0);
}

void AsyGLRender::deleteCaptureFramebuffer()
{
  glBindFramebuffer(GL_FRAMEBUFFER,0);
  if(captureFBO) {
    glDeleteFramebuffers(1,&captureFBO);
    captureFBO=0;
  }
  if(captureTex) {
    glDeleteTextures(1,&captureTex);
    captureTex=0;
  }
  if(captureDepthRB) {
    glDeleteRenderbuffers(1,&captureDepthRB);
    captureDepthRB=0;
  }
}

// Bind the capture pair and clear it. Called for the whole of a mixed frame, so
// that the opaque capture, the transparent count and the transparent accumulate
// all depth-test against one single-sample attachment pair: that is what keeps
// the transparency path single-sample end to end. An opaque-only scene never
// comes here and keeps hardware MSAA.
void AsyGLRender::bindCaptureFramebuffer()
{
  glBindFramebuffer(GL_FRAMEBUFFER,captureFBO);

  // alpha=0 is the "no opaque geometry here" sentinel blend.glsl tests; rgb is
  // meaningless wherever alpha is 0. Depth clears to the far plane, as the
  // window's own depth buffer does.
  glClearColor(0.f,0.f,0.f,0.f);
  glClearDepth(1.0);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  // Put the window's clear color back at once: glClear has already latched
  // these values, and every later clear of the default framebuffer -- an
  // opaque-only frame, the tail of Export -- must still use Background.
  // The depth value above is deliberately left as set rather than saved and
  // restored like the color one: 1.0 is also the GL default and this is the
  // only glClearDepth() call in the tree, so there is nothing to put back, and
  // a glGetDoublev per frame would buy nothing.
  glClearColor(Background[0],Background[1],Background[2],Background[3]);
}

void AsyGLRender::initShaders()
{
  // Work around FE_INVALID in Mesa/libgallium during shader compilation.
  // Traps stay masked for the rest of initialization: everything below is shader
  // and driver code, and the only Asymptote arithmetic is integer bookkeeping
  // that cannot raise (#667).
  fpu_scope scope(false);
  Nlights = nlights == 0 ? 0 : std::max(Nlights, nlights);
  nmaterials = materials.size();

  string zero=locateFile(SHADERS+"zero.glsl");
  string compress=locateFile(SHADERS+"compress.glsl");
  string vertex=locateFile(SHADERS+"vertex.glsl");
  string count=locateFile(SHADERS+"count.glsl");
  string fragment=locateFile(SHADERS+"fragment.glsl");
  string screen=locateFile(SHADERS+"screen.glsl");

  if(zero.empty() || compress.empty() || vertex.empty() || fragment.empty() ||
     screen.empty() || count.empty())
    noShaders();

  // Only try compute shaders if GPUindexing is explicitly enabled
  if(GPUindexing) {
    initComputeShaders();
  }

  std::vector<ShaderfileModePair> shaders(2);
  std::vector<std::string> shaderParams;

  // IBL is a runtime uniform (see the `ibl` uniform in the fragment
  // shader); environment images are loaded lazily in updateIBL().

  shaders[0]=ShaderfileModePair(vertex.c_str(),GL_VERTEX_SHADER);

#ifdef HAVE_SSBO
  if(GPUindexing)
    shaderParams.push_back("GPUINDEXING");
  if(GPUcompress)
    shaderParams.push_back("GPUCOMPRESS");
  shaders[1]=ShaderfileModePair(count.c_str(),GL_FRAGMENT_SHADER);
  countShader=compileAndLinkShader(shaders,shaderParams,true,false,true);
  if(countShader)
    shaderParams.push_back("HAVE_SSBO");
#else
  countShader=0;
#endif

  ssbo=countShader;
  if(!ssbo) {
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  }

  if(!ssbo && settings::verbose > 2)
    cout << "No SSBO support; order-independent transparency unavailable"
         << endl;

  // Opaque capture is how the opaque base of a mixed scene reaches the blend
  // pass: fragments are captured into a framebuffer attachment instead of being
  // demoted into the transparent lists. It is unconditional wherever there is an
  // A-buffer to keep them out of -- without SSBOs there are no PSI lists (that
  // path sorts on the CPU and blends with the hardware), so there is nothing for
  // it to replace.
  capture = ssbo;
  if(capture) {
    // The variant is baked into the shaders below, so the driver has to be
    // asked now whether it can back a float capture attachment at all.
    probeCaptureFormat();
    if(!capturePossible)
      // Fall back to demotion, which needs neither an attachment nor any
      // extension beyond the SSBOs this path already requires: every opaque
      // fragment goes into the lists instead. Correct, but the work the depth
      // test has already settled is redone per fragment.
      capture=false;
  }

  shaders[1]=ShaderfileModePair(fragment.c_str(),GL_FRAGMENT_SHADER);
  shaderParams.push_back("MATERIAL");
  // Orthographic mode is a runtime uniform (see the `orthographic` uniform
  // in the vertex shader), not a #define.

  ostringstream lights,materials,opaque;
  lights << "Nlights " << Nlights;
  shaderParams.push_back(lights.str().c_str());
  materials << "Nmaterials " << nmaterials;
  shaderParams.push_back(materials.str().c_str());

  // WIDTH selects the point-size path in the vertex shader and, in the fragment
  // shader, excludes the accumulate path. Points are captured like every other
  // opaque batch -- OPAQUECAPTURE is what lets the capture store apply despite
  // WIDTH -- so slot 0 carries it for a mixed scene and slot 1 draws straight
  // into the window for an opaque-only one. Without capture both slots are the
  // same plain program, which is what points have always been.
  shaderParams.push_back("WIDTH");
  if(capture) {
    shaderParams.push_back("OPAQUECAPTURE");
    pixelShader[0]=compileAndLinkShader(shaders,shaderParams,ssbo);
    shaderParams.pop_back();
  } else
    pixelShader[0]=compileAndLinkShader(shaders,shaderParams,ssbo);
  pixelShader[1]=compileAndLinkShader(shaders,shaderParams,ssbo);
  shaderParams.pop_back();

  // NORMAL selects the lit path in both shaders and, with it, the vertex
  // shader's material resolution; COLOR declares the per-vertex color attribute.
  // Both are needed by everything below -- GENERAL reads `color` in its
  // negative-material-index branch (a negative index is the signal for
  // vertex-dependent colors), and TRANSPARENT needs NORMAL for the pen's alpha
  // rather than the material's emissive -- so, as before, each is pushed once
  // and never popped until the clear() at the end. Only pixelShader is built
  // without them.
  shaderParams.push_back("NORMAL");

  // Slot 0 of each geometry array draws opaque geometry in a *mixed* scene and
  // slot 1 in an opaque-only one (see drawBuffers()). With capture, slot 0
  // writes the captured opaque base to the framebuffer attachment; without it
  // the fragment is demoted into the transparent lists. It appends and removes
  // its own define, so the caller's accumulator is untouched.
  auto compileMixed=[&]()->GLint {
    if(!capture)
      return compileAndLinkShader(shaders,shaderParams,ssbo);

    shaderParams.push_back("OPAQUECAPTURE");
    GLint p=compileAndLinkShader(shaders,shaderParams,ssbo);
    shaderParams.pop_back();
    return p;
  };

  // materialData: single pens, no per-vertex colors.
  materialShader[0]=compileMixed();
  shaderParams.push_back("OPAQUE");
  materialShader[1]=compileAndLinkShader(shaders,shaderParams,ssbo);
  shaderParams.pop_back();

  shaderParams.push_back("COLOR");
  colorShader[0]=compileMixed();
  shaderParams.push_back("OPAQUE");
  colorShader[1]=compileAndLinkShader(shaders,shaderParams,ssbo);
  shaderParams.pop_back();

  // triangleData: GENERAL is 1-based and uses the sign bit for vertex-dependent
  // colors, so it needs COLOR as well as NORMAL.
  shaderParams.push_back("GENERAL");
  generalShader[0]=compileMixed();
  shaderParams.push_back("OPAQUE");
  generalShader[1]=compileAndLinkShader(shaders,shaderParams,ssbo);
  shaderParams.pop_back();

  shaderParams.push_back("TRANSPARENT");
  transparentShader=compileAndLinkShader(shaders,shaderParams,ssbo);
  shaderParams.clear();

  if(ssbo) {
    if(GPUindexing)
      shaderParams.push_back("GPUINDEXING");
    shaders[0]=ShaderfileModePair(screen.c_str(),GL_VERTEX_SHADER);
    shaders[1]=ShaderfileModePair(compress.c_str(),GL_FRAGMENT_SHADER);
    compressShader=compileAndLinkShader(shaders,shaderParams,ssbo);
    if(GPUindexing)
      shaderParams.pop_back();
    else {
      shaders[1]=ShaderfileModePair(zero.c_str(),GL_FRAGMENT_SHADER);
      zeroShader=compileAndLinkShader(shaders,shaderParams,ssbo);
    }
    initBlendShader();
  }
  lastshader=-1;

  if(vao == 0)
    setBuffers();
}

void AsyGLRender::deleteComputeShaders()
{
  glDeleteProgram(sum1Shader);
  glDeleteProgram(sum2Shader);
  glDeleteProgram(sum3Shader);
}

void AsyGLRender::deleteBlendShader()
{
  glDeleteProgram(blendShader);
  glDeleteProgram(blendShaderBig);
}

void AsyGLRender::deleteShaders()
{
  if(ssbo) {
    deleteBlendShader();
    if(GPUindexing)
      deleteComputeShaders();
    else
      glDeleteProgram(zeroShader);
    glDeleteProgram(countShader);
    glDeleteProgram(compressShader);
  }

  if (transparentShader != 0)
    glDeleteProgram(transparentShader);
  for(unsigned int opaque=0; opaque < 2; ++opaque) {
    if (generalShader[opaque] != 0)
      glDeleteProgram(generalShader[opaque]);
    if (colorShader[opaque] != 0)
      glDeleteProgram(colorShader[opaque]);
    if (materialShader[opaque] != 0)
      glDeleteProgram(materialShader[opaque]);
  }
  for(int pixel=0; pixel < 2; ++pixel) {
    if (pixelShader[pixel] != 0)
      glDeleteProgram(pixelShader[pixel]);
  }
}

void AsyGLRender::rebuildShaders()
{
  deleteShaders();
  initShaders(); // leaves capture off while capturePossible is clear
  captureFailed=false;
}

void AsyGLRender::drawFrame()
{
  // Shaders are recompiled when the baked-in light/material counts must grow
  // (array sizes), or when a capture attempt could not build its attachment at
  // a valid size and left the compiled OPAQUECAPTURE variants unusable (see
  // drawBuffers()).  A decrease, or outline mode's runtime nlights=0, is
  // handled by the nlights runtime uniform and needs no recompilation.
  if(nlights > Nlights || materials.size() > nmaterials || captureFailed)
    rebuildShaders();

  // The sRGB conversion is done in the fragment/blend shaders via the
  // runtime `srgb` uniform, so the framebuffer's sRGB capability is not
  // needed; keep the hardware conversion off to avoid double conversion.
  glDisable(GL_FRAMEBUFFER_SRGB);

  // Set viewport before clearing (in case it wasn't set)
  // Skip during export - tile iteration handles viewport for tiling
  if(!exporting)
    glViewport(0, 0, Width, Height);

  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  // Use member variables from AsyGLRender (following Vulkan pattern)
  if(xmin >= xmax || ymin >= ymax || Zmin >= Zmax) return;

  drawBuffers();

  // drawBuffers() can still abandon capture after the shaders were compiled:
  // the driver may refuse the attachment at this size even though the 1x1 probe
  // passed. Redraw once on the demote path rather than leaving an empty frame,
  // because during tiled export each drawFrame() result is read back immediately
  // and a bare return there ships one blank tile. The abandoned call returned
  // before drawing anything and the window still holds this frame's clear, so
  // only the programs need to change. This cannot loop: rebuildShaders() clears
  // captureFailed and initShaders() keeps capture off for the session once
  // capturePossible is clear. (The check at the top of this function stays as a
  // fallback -- Export()'s tail calls drawBuffers() directly, where nothing else
  // would clear the flag.)
  if(captureFailed) {
    rebuildShaders();
    drawBuffers();
  }

  if(queueExport) {
    queueExport=false;
    Export();
  }
}

void AsyGLRender::Export(int)
{
  size_t ndata=3*fullWidth*fullHeight;
  if(ndata == 0) return;
  glReadBuffer(GL_BACK_LEFT);
  glPixelStorei(GL_PACK_ALIGNMENT,1);
  glFinish();
  exporting=true;

  try {
    unsigned char *data=new unsigned char[ndata];
    if(data) {
      camp::TileContext tr;
      int maxTileW = std::min(maxTileWidth, Width);
      int maxTileH = std::min(maxTileHeight, Height);
      int numCols = ceilquotient(fullWidth, maxTileW);
      int numRows = ceilquotient(fullHeight, maxTileH);
      int tileW = ceilquotient(fullWidth, numCols);
      int tileH = ceilquotient(fullHeight, numRows);
      if(settings::verbose > 1)
        cout << "Exporting " << Prefix << " as " << fullWidth << "x"
             << fullHeight << " image using tiles of size "
             << tileW << "x" << tileH << endl;

      int border = std::min(std::min(1, (numCols - 1) / 2), (numRows - 1) / 2);
      tr.setTileSize(tileW,tileH,border);
      tr.setImageSize(fullWidth,fullHeight);

      setDimensions(fullWidth,fullHeight,X/Width*fullWidth,Y/Width*fullWidth);

      size_t count=0;
      if(haveScene) {
        if(orthographic)
          tr.setOrtho(xmin,xmax,ymin,ymax,-Zmax,-Zmin);
        else
          tr.setFrustum(xmin,xmax,ymin,ymax,-Zmax,-Zmin);
      }
      do {
        tr.beginTile();
        glViewport(0, 0, tr.getCurrentTileWidth(), tr.getCurrentTileHeight());
        if(haveScene) {
          if(orthographic)
            ortho(tr.getLeft(), tr.getRight(), tr.getBottom(), tr.getTop(), tr.getZNear(), tr.getZFar());
          else
            frustum(tr.getLeft(), tr.getRight(), tr.getBottom(), tr.getTop(), tr.getZNear(), tr.getZFar());
          remesh=true;
          redraw=true;
          prepareScene();
        }
        drawFrame();
        lastshader=-1;

        // Efficient direct readback -- single glReadPixels into final buffer
        GLint srcX  = tr.getSrcX();
        GLint srcY  = tr.getSrcY();
        GLint srcW  = tr.getSrcWidth();
        GLint srcH  = tr.getSrcHeight();
        GLint destX = tr.getDestX();
        GLint destY = tr.getDestY();

        glPixelStorei(GL_PACK_ROW_LENGTH, fullWidth);
        glPixelStorei(GL_PACK_SKIP_ROWS, destY);
        glPixelStorei(GL_PACK_SKIP_PIXELS, destX);
        glReadPixels(srcX, srcY, srcW, srcH, GL_RGB, GL_UNSIGNED_BYTE, data);

        ++count;
      } while (tr.endTile());

      if(settings::verbose > 1)
        cout << count << " tile" << (count != 1 ? "s" : "") << " drawn" << endl;

      picture pic;
      drawRawImage *Image=NULL;
      double w=oWidth;
      double h=oHeight;
      double Aspect=((double) fullWidth)/fullHeight;
      if(w > h*Aspect) w=(int) (h*Aspect+0.5);
      else h=(int) (w/Aspect+0.5);
      // Render an antialiased image.

      Image=new drawRawImage(data,fullWidth,fullHeight,
                             transform(0.0,0.0,w,0.0,0.0,h),
                             antialias);
      pic.append(Image);

      pic.shipout(NULL,Prefix,Format,false,ViewExport);
      if(Image)
        delete Image;
      delete[] data;
    }
  } catch(handled_error const&) {
  } catch(std::bad_alloc&) {
    outOfMemory();
  }
  // Restore viewport and redraw full scene so back buffer has correct content
  // (matches Vulkan pattern which renders export to separate framebuffer)
  glViewport(0, 0, Width, Height);
  setProjection();
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  remesh=true;
  redraw=true;
  prepareScene();
  drawBuffers();


#ifdef HAVE_PTHREAD
  if(threads && readyAfterExport) {
    readyAfterExport=false;
    threadMgr.endwait(threadMgr.readySignal,threadMgr.readyLock);
  }
#endif

  exporting=false;
  initSSBO=true;
}

// Return the greatest power of 2 less than or equal to n.
inline unsigned int floorpow2(unsigned int n)
{
  n |= n >> 1;
  n |= n >> 2;
  n |= n >> 4;
  n |= n >> 8;
  n |= n >> 16;
  return n-(n >> 1);
}

void quit()
{
  gl->quit();
}

void AsyGLRender::cycleMode()
{
  // Call base class to handle mode cycling and ibl
  AsyRender::cycleMode();

  if(ssbo)
    initSSBO=true;

  switch(mode) {
    case DRAWMODE_NORMAL: // regular
      nlights=nlights0;  // Restore original number of lights
      lastshader=-1;
      glPolygonMode(GL_FRONT_AND_BACK,GL_FILL);
      break;
    case DRAWMODE_OUTLINE: // outline
      // Unlit rendering at runtime: the nlights uniform drives the BRDF
      // loop (zero iterations) and the vertex shader's unlit-color path,
      // so no shader recompilation is needed
      nlights=0;
      lastshader=-1;
      glPolygonMode(GL_FRONT_AND_BACK,GL_LINE);
      break;
    case DRAWMODE_WIREFRAME: // wireframe
      // No shader change is needed: the fragment shader behaves the same
      // in all modes (see the discard in the OIT accumulate path), so
      // mode switching needs no recompilation
      lastshader=-1;
      break;
  }
}

bool NVIDIA()
{
#ifdef GL_SHADING_LANGUAGE_VERSION
  const char *GLSL_VERSION=(const char *)
    glGetString(GL_SHADING_LANGUAGE_VERSION);
#else
  const char *GLSL_VERSION="";
#endif
  return string(GLSL_VERSION).find("NVIDIA") != string::npos;
}

string getLightIndex(size_t const& index, string const& fieldName) {
  ostringstream buf;
  buf << "lights[" << index << "]." << fieldName;
  return Strdup(buf.str());
}

string getCenterIndex(size_t const& index) {
  ostringstream buf;
  buf << "Centers[" << index << "]";
  return Strdup(buf.str());
}

template<class T>
void registerBuffer(const std::vector<T>& buffervector, GLuint& bufferIndex,
                    bool copy, GLenum type=GL_ARRAY_BUFFER) {
  if(!buffervector.empty()) {
    if(bufferIndex == 0) {
      glGenBuffers(1,&bufferIndex);
      copy=true;
    }
    glBindBuffer(type,bufferIndex);
    if(copy)
      glBufferData(type,buffervector.size()*sizeof(T),
                   buffervector.data(),GL_STATIC_DRAW);
  }
}

void AsyGLRender::clearCount()
{
  glUseProgram(zeroShader);
  lastshader=zeroShader;
  glUniform1ui(glGetUniformLocation(zeroShader,"width"),Width);
  {
    fpu_scope scope(false); // Work around FE_INVALID
    glDrawArrays(GL_TRIANGLES, 0, 3);
  }
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void AsyGLRender::compressCount()
{
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glUseProgram(compressShader);
  lastshader=compressShader;
  glUniform1ui(glGetUniformLocation(compressShader,"width"),Width);
  {
    fpu_scope scope(false); // Work around FE_INVALID
    glDrawArrays(GL_TRIANGLES, 0, 3);
  }
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
}

void AsyGLRender::partialSums(bool readSize)
{
  // Compute partial sums on the GPU
  glUseProgram(sum1Shader);
  glDispatchCompute(g,1,1);

  glUseProgram(sum2Shader);
  glUniform1ui(glGetUniformLocation(sum2Shader,"blockSize"),
               ceilquotient(g,localSize));
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  glDispatchCompute(1,1,1);

  glUseProgram(sum3Shader);
  glUniform1ui(glGetUniformLocation(sum3Shader,"final"),elements-1);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  glDispatchCompute(g,1,1);
}

void AsyGLRender::resizeFragmentBuffer()
{
  if(GPUindexing) {
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,feedbackBuffer);
    GLuint *feedback=(GLuint *) glMapBuffer(GL_SHADER_STORAGE_BUFFER,GL_READ_ONLY);

    // feedback[0] is the previous frame's max per-pixel fragment count
    // (reduced in sum3.glsl from the count buffer; see switchBlendPipeline
    // in renderBase).
    switchBlendPipeline(feedback[0]);
    fragments=feedback[1];
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
  }

  if(fragments > maxFragments) {
    // Initialize the alpha buffer
    maxFragments=11*fragments/10;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,fragmentBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,maxFragments*sizeof(vec4),
                 NULL,GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,4,fragmentBuffer);


    glBindBuffer(GL_SHADER_STORAGE_BUFFER,depthBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,maxFragments*sizeof(GLfloat),
                 NULL,GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,5,depthBuffer);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,feedbackBuffer);
  }
}

void AsyGLRender::refreshBuffers()
{
  GLuint zero=0;
  pixels=(Width+1)*(Height+1);

  if(initSSBO) {
    processors=1;

    GLuint Pixels;
    if(GPUindexing) {
      GLuint G=ceilquotient(pixels,groupSize);
      Pixels=groupSize*G;

      GLuint globalSize=localSize*ceilquotient(G,localSize);
      glBindBuffer(GL_SHADER_STORAGE_BUFFER,globalSumBuffer);
      glBufferData(GL_SHADER_STORAGE_BUFFER,globalSize*sizeof(GLuint),NULL,
                   GL_DYNAMIC_READ);
      glClearBufferData(GL_SHADER_STORAGE_BUFFER,GL_R32UI,GL_RED_INTEGER,
                        GL_UNSIGNED_INT,&zero);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER,3,globalSumBuffer);
    } else Pixels=pixels;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,offsetBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,(Pixels+2)*sizeof(GLuint),
                 NULL,GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,0,offsetBuffer);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,countBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,(Pixels+2)*sizeof(GLuint),
                 NULL,GL_DYNAMIC_DRAW);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER,GL_R32UI,GL_RED_INTEGER,
                      GL_UNSIGNED_INT,&zero); // Clear count[] and maxDepth
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,2,countBuffer);

    if(GPUcompress) {
      GLuint one=1;
      glBindBuffer(GL_ATOMIC_COUNTER_BUFFER,elementsBuffer);
      glBufferData(GL_ATOMIC_COUNTER_BUFFER,sizeof(GLuint),&one,
                   GL_DYNAMIC_DRAW);
      glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER,0,elementsBuffer);

      glBindBuffer(GL_SHADER_STORAGE_BUFFER,indexBuffer);
      glBufferData(GL_SHADER_STORAGE_BUFFER,pixels*sizeof(GLuint),
                   NULL,GL_DYNAMIC_DRAW);
      glClearBufferData(GL_SHADER_STORAGE_BUFFER,GL_R32UI,GL_RED_INTEGER,
                        GL_UNSIGNED_INT,&zero); // Clear index buffer
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER,1,indexBuffer);
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,feedbackBuffer);
    glBufferData(GL_SHADER_STORAGE_BUFFER,2*sizeof(GLuint),NULL,
                 GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,8,feedbackBuffer);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,feedbackBuffer);
    initSSBO=false;
  }

  // Determine the fragment offsets

  if(exporting && GPUindexing && !GPUcompress) {
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,countBuffer);
    glClearBufferData(GL_SHADER_STORAGE_BUFFER,GL_R32UI,GL_RED_INTEGER,
                      GL_UNSIGNED_INT,&zero);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,feedbackBuffer);
  }

  // The opaque count draws exist only for demotion, where every opaque fragment
  // lands in the PSI lists and has to be counted with them. With capture it never
  // does, and counting it would reserve region space that is never filled and
  // inflate every pixel's list extent. Over-counting does not crash; it silently
  // produces wrong pixels.
  if(!capture) {
    drawBuffer(lineData,countShader,false,1);
    drawBuffer(materialData,countShader,false,4);
    drawBuffer(colorData,countShader,true,4);
    drawBuffer(triangleData,countShader,true,4);
  }

  glDepthMask(GL_FALSE); // Don't write to depth buffer
  glDisable(GL_MULTISAMPLE);
  drawBuffer(transparentData,countShader,true,4);
  glEnable(GL_MULTISAMPLE);
  glDepthMask(GL_TRUE); // Write to depth buffer

  if(GPUcompress) {
    compressCount();
    GLuint *p=(GLuint *) glMapBuffer(GL_ATOMIC_COUNTER_BUFFER,GL_READ_WRITE);
    elements=GPUindexing ? p[0] : p[0]-1;
    p[0]=1;
    glUnmapBuffer(GL_ATOMIC_COUNTER_BUFFER);
    if(elements == 0) return;
  } else
    elements=pixels;

  if(GPUindexing) {
    // Ensure fragment shader writes to countBuffer are visible to compute shaders.
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

    g=ceilquotient(elements,groupSize);
    elements=groupSize*g;

    if(settings::verbose > timePartialSumVerbosity) {
      static bool first=true;
      if(first) {
        partialSums();
        first=false;
      }
      unsigned int N=10000;
      stopWatch Timer;
      for(unsigned int i=0; i < N; ++i)
        partialSums();
      glFinish();
      double T=Timer.seconds()/N;
      cout << "elements=" << elements << endl;
      cout << "Tmin (ms)=" << T*1e3 << endl;
      cout << "Megapixels/second=" << elements/T/1e6 << endl;
    }

    partialSums(true);
  } else {
    size_t size=elements*sizeof(GLuint);

    // Compute partial sums on the CPU
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,countBuffer);
    GLuint *p=(GLuint *) glMapBufferRange(GL_SHADER_STORAGE_BUFFER,
                                          0,size+sizeof(GLuint),
                                              GL_MAP_READ_BIT);
    GLuint *count=p+1;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,offsetBuffer);
    GLuint *offset=(GLuint *) glMapBufferRange(GL_SHADER_STORAGE_BUFFER,
                                               0,size,
                                               GL_MAP_WRITE_BIT);

    size_t Offset=offset[0]=count[0];
    // Max per-pixel fragment count (CPU path; the GPU path gets it from
    // sum3.glsl via the feedback buffer)
    GLuint maxDepth=count[0];
    for(size_t i=1; i < elements; ++i) {
      if(count[i] > maxDepth)
        maxDepth=count[i];
      offset[i]=Offset += count[i];
    }
    fragments=Offset;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,offsetBuffer);
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER,countBuffer);
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);

    if(exporting) {
      glBindBuffer(GL_SHADER_STORAGE_BUFFER,countBuffer);
      glClearBufferData(GL_SHADER_STORAGE_BUFFER,GL_R32UI,GL_RED_INTEGER,
                        GL_UNSIGNED_INT,&zero);
    } else
      clearCount();

    switchBlendPipeline(maxDepth);
  }
  lastshader=-1;
}

void AsyGLRender::setUniformsOpenGL(GLint shader)
{
  // Both point programs skip the normal matrix and the width uniform, which
  // only the lit geometry shaders declare.
  bool normal=shader != pixelShader[0] && shader != pixelShader[1];

  if(shader != lastshader) {
    glUseProgram(shader);

    // Cache uniform locations when shader changes
    projViewLoc = glGetUniformLocation(shader,"projViewMat");
    viewMatLoc = glGetUniformLocation(shader,"viewMat");
    normMatLoc = glGetUniformLocation(shader,"normMat");

    if(normal)
      glUniform1ui(glGetUniformLocation(shader,"width"),Width);
  }

  glUniformMatrix4fv(projViewLoc,1,GL_FALSE,
                     value_ptr(mat4(projViewMat)));

  glUniformMatrix4fv(viewMatLoc,1,GL_FALSE,
                     value_ptr(mat4(viewMat)));
  if(normal)
    glUniformMatrix3fv(normMatLoc,1,GL_FALSE,
                       value_ptr(mat3(normMat)));

  if(shader == countShader) {
    lastshader=shader;
    return;
  }

  if(shader != lastshader) {
    lastshader=shader;
    glUniform1ui(glGetUniformLocation(shader,"nlights"),nlights);
    // Apply the srgb setting on every program switch so changes take
    // effect dynamically (the conversion happens in the shader)
    glUniform1i(glGetUniformLocation(shader,"srgb"),
                getSetting<bool>("srgb") ? 1 : 0);
    // IBL flag follows the (mode-aware) ibl member, which the base class
    // updates from the setting (outline mode disables it)
    glUniform1i(glGetUniformLocation(shader,"ibl"), ibl ? 1 : 0);
    // Orthographic flag is consumed by the vertex shader (see ViewPosition)
    glUniform1i(glGetUniformLocation(shader,"orthographic"),
                orthographic ? 1 : 0);

    for(size_t i=0; i < nlights; ++i) {
      triple Lighti=Lights[i];
      double *Diffusei= LightsDiffuse+4*i;
      glUniform3f(glGetUniformLocation(shader,
                                       getLightIndex(i,"direction").c_str()),
                  (GLfloat) Lighti.getx(),(GLfloat) Lighti.gety(),
                  (GLfloat) Lighti.getz());

      glUniform3f(glGetUniformLocation(shader,
                                       getLightIndex(i,"color").c_str()),
                  (GLfloat) Diffusei[0],(GLfloat) Diffusei[1],
                  (GLfloat) Diffusei[2]);
    }

    // The IBL samplers must always reference valid textures: the loaded
    // environment images when IBL is on, small placeholders otherwise
    // (mirrors the Vulkan placeholder descriptors)
    if(ibl)
      updateIBL();
    initPlaceholderTextures();
    (ibl ? iblbrdfTex : placeholderBRDFTex)
      .setUniform(glGetUniformLocation(shader, "reflBRDFSampler"));
    (ibl ? irradianceTex : placeholderIrradianceTex)
      .setUniform(glGetUniformLocation(shader, "diffuseSampler"));
    (ibl ? reflTexturesTex : placeholderReflTex)
      .setUniform(glGetUniformLocation(shader, "reflImgSampler"));
  }

  // Bind global materials buffer
  GLuint binding=0;
  GLuint blockindex=glGetUniformBlockIndex(shader,"MaterialBuffer");
  if(blockindex != GL_INVALID_INDEX) {
    glUniformBlockBinding(shader,blockindex,binding);
    bool copy=shouldUpdateBuffers;
    registerBuffer(materials, materialsBuffer, copy, GL_UNIFORM_BUFFER);
    shouldUpdateBuffers=false;
    glBindBufferBase(GL_UNIFORM_BUFFER, binding, materialsBuffer);
  }
}

void AsyGLRender::drawBuffer(VertexBuffer& data, GLint shader, bool color, unsigned int drawType)  // drawType: 0=GL_POINTS, 1=GL_LINES, 4=GL_TRIANGLES
{
  if(data.indices.empty()) return;

  // Check for OpenGL errors before drawing

  if(settings::verbose > 3) {
    GLenum err = glGetError();
    if(err != GL_NO_ERROR) {
     cerr << "drawBuffer: OpenGL error at start: " << err << endl;
    }
  }
  bool normal=shader != pixelShader[0] && shader != pixelShader[1];

  bool copy = (remesh || data.renderCount < 1) && !copied;

  // Get persistent GL buffer handles for this VertexBuffer instance
  auto& glBuf = glBuffers[&data];

  // Upload vertex data using persistent buffer
  if(color) {
    registerBuffer(data.colorVertices, glBuf.vertexBuffer, copy, GL_ARRAY_BUFFER);
  } else if(normal) {
    registerBuffer(data.materialVertices, glBuf.vertexBuffer, copy, GL_ARRAY_BUFFER);
  } else {
    registerBuffer(data.pointVertices, glBuf.vertexBuffer, copy, GL_ARRAY_BUFFER);
  }

  // Upload index data using persistent buffer
  registerBuffer(data.indices, glBuf.indexBuffer, copy, GL_ELEMENT_ARRAY_BUFFER);

  setUniformsOpenGL(shader);

  // Position attribute (3 floats)
  if(color) {
    glVertexAttribPointer(positionAttrib, 3, GL_FLOAT, GL_FALSE, sizeof(ColorVertex),
                          (void *) offsetof(ColorVertex, position));
  } else if(normal) {
    glVertexAttribPointer(positionAttrib, 3, GL_FLOAT, GL_FALSE, sizeof(MaterialVertex),
                          (void *) offsetof(MaterialVertex, position));
  } else {
    glVertexAttribPointer(positionAttrib, 3, GL_FLOAT, GL_FALSE, sizeof(PointVertex),
                          (void *) offsetof(PointVertex, position));
  }
  glEnableVertexAttribArray(positionAttrib);

  if(normal && nlights > 0) {
    // Normal attribute (3 floats)
    glVertexAttribPointer(normalAttrib, 3, GL_FLOAT, GL_FALSE,
                          color ? sizeof(ColorVertex) : sizeof(MaterialVertex),
                          (void *) offsetof(MaterialVertex, normal));
    glEnableVertexAttribArray(normalAttrib);
  } else if(!normal) {
    // Width attribute for points (1 float)
    glVertexAttribPointer(widthAttrib, 1, GL_FLOAT, GL_FALSE, sizeof(PointVertex),
                          (void *) offsetof(PointVertex, width));
    glEnableVertexAttribArray(widthAttrib);
  }

  // Material index attribute (1 int)
  if(color) {
    glVertexAttribIPointer(materialAttrib, 1, GL_INT, sizeof(ColorVertex),
                           (void *) offsetof(ColorVertex, material));
  } else if(normal) {
    glVertexAttribIPointer(materialAttrib, 1, GL_INT, sizeof(MaterialVertex),
                           (void *) offsetof(MaterialVertex, material));
  } else {
    glVertexAttribIPointer(materialAttrib, 1, GL_INT, sizeof(PointVertex),
                           (void *) offsetof(PointVertex, material));
  }
  glEnableVertexAttribArray(materialAttrib);

  if(color) {
    // Color attribute (4 floats)
    glVertexAttribPointer(colorAttrib, 4, GL_FLOAT, GL_FALSE, sizeof(ColorVertex),
                          (void *) offsetof(ColorVertex, color));
    glEnableVertexAttribArray(colorAttrib);
  }

  {
    fpu_scope scope(false); // Work around FE_INVALID
    glDrawElements(drawType, data.indices.size(), GL_UNSIGNED_INT, (void *) 0);
  }

  // Disable attribute arrays but keep VAO bound for next draw call
  glDisableVertexAttribArray(positionAttrib);
  if(normal && nlights > 0)
    glDisableVertexAttribArray(normalAttrib);
  if(!normal)
    glDisableVertexAttribArray(widthAttrib);
  glDisableVertexAttribArray(materialAttrib);
  if(color)
    glDisableVertexAttribArray(colorAttrib);

  glBindBuffer(GL_UNIFORM_BUFFER, 0);
  glBindBuffer(GL_ARRAY_BUFFER, 0);
  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
}

void AsyGLRender::drawPoints()
{
  // Slot by Opaque, as every geometry draw does: the capture variant writes the
  // framebuffer attachment in a mixed scene, the plain one the window in an
  // opaque-only frame.
  drawBuffer(pointData,pixelShader[Opaque],false,0);  // GL_POINTS
  pointData.renderCount++;
}

void AsyGLRender::drawLines()
{
  drawBuffer(lineData,materialShader[Opaque],false,1);  // GL_LINES
  lineData.renderCount++;
}

void AsyGLRender::drawMaterials()
{
  drawBuffer(materialData,materialShader[Opaque]);  // default GL_TRIANGLES
  materialData.renderCount++;
}

void AsyGLRender::drawColors()
{
  drawBuffer(colorData,colorShader[Opaque],true);  // default GL_TRIANGLES
  colorData.renderCount++;
}

void AsyGLRender::drawTriangles()
{
  drawBuffer(triangleData,generalShader[Opaque],true);  // default GL_TRIANGLES
  triangleData.renderCount++;
}

void AsyGLRender::aBufferTransparency()
{
  // Collect transparent fragments
  glDepthMask(GL_FALSE); // Disregard depth
  drawBuffer(transparentData,transparentShader,true);
  glDepthMask(GL_TRUE); // Respect depth

  // The capture texture is attached to captureFBO, and GL forbids sampling an
  // image that is attached to the framebuffer being drawn, so the blend pass
  // cannot run there. An opaque-only frame never bound captureFBO, so rebinding
  // the default framebuffer is a no-op for it.
  glBindFramebuffer(GL_FRAMEBUFFER,0);

  // Blend transparent fragments (small/big variant selected by
  // switchBlendPipeline from the previous frame's max fragment count)
  glDisable(GL_DEPTH_TEST);
  GLint program=blendBig ? blendShaderBig : blendShader;
  glUseProgram(program);
  lastshader=program;
  glUniform1ui(glGetUniformLocation(program,"width"),Width);
  glUniform4f(glGetUniformLocation(program,"background"),
              Background[0],Background[1],Background[2],
              Background[3]);
  glUniform1i(glGetUniformLocation(program,"srgb"),
              getSetting<bool>("srgb") ? 1 : 0);
  if(captureFrame) {
    // Unit 0 is free: the IBL samplers use 4-6 (see initPlaceholderTextures),
    // and camp::AGLTexture::setUniform leaves unit 0 active.
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D,captureTex);
    glUniform1i(glGetUniformLocation(program,"capTex"),0);
  }
  {
    fpu_scope scope(false); // Work around FE_INVALID
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glDrawArrays(GL_TRIANGLES,0,3);
  }
  glEnable(GL_DEPTH_TEST);
}

void AsyGLRender::drawTransparent()
{
  if(ssbo) {
    glDisable(GL_MULTISAMPLE);
    aBufferTransparency();
    glEnable(GL_MULTISAMPLE);
  } else {
    sortTriangles();
    glDepthMask(GL_FALSE); // Don't write to depth buffer
    drawBuffer(transparentData,transparentShader,true,4);
    glDepthMask(GL_TRUE); // Write to depth buffer
  }
  transparentData.renderCount++;
}

void AsyGLRender::drawBuffers()
{
  copied=false;

  Opaque=transparentData.indices.empty();
  bool transparent=!Opaque;
  // Capture is how the opaque base of a *mixed* scene reaches the blend pass.
  // An opaque-only scene keeps hardware MSAA by drawing straight into the
  // (possibly multisampled) default framebuffer, which is why the two cases
  // cannot share one render target. `capture` already implies SSBO
  // transparency -- see initShaders().
  captureFrame=capture && transparent;
  if(captureFrame) {
    initCaptureFramebuffer();
    if(captureFBO) {
      bindCaptureFramebuffer();
    } else if(Width > 0 && Height > 0) {
      // The attachment could not be built at a valid size. The compiled
      // variants assume it exists, so carrying on would draw the opaque base
      // straight into the window -- linear color with gl_FragCoord.z in the
      // alpha channel -- and the blend pass would sample an unbound capTex:
      // silent corruption rather than a degraded image. Demotion is the only
      // path left, so abandon capture for the session; drawFrame() sees
      // captureFailed and rebuilds the shaders without OPAQUECAPTURE, after
      // which initShaders() keeps capture off because capturePossible is now
      // clear. Returning here draws nothing this frame, but nothing is lost:
      // no geometry has been drawn yet and the default framebuffer is still
      // bound, so there is no partial image to undo.
      capturePossible=false;
      capture=false;
      captureFailed=true;
      return;
    } else {
      // No valid drawing-buffer size yet (a 0x0 window rasterises nothing), so
      // keep the capture path and retry next frame rather than abandoning it
      // over a transient condition.
      captureFrame=false;
    }
  }

  if(ssbo) {
    if(transparent) {
      refreshBuffers();
      // One call site for every opaque-base strategy, as in
      // AsyVkRender::preDrawBuffers(). resizeFragmentBuffer() needs only the
      // count/compute results, and when it grows fragmentBuffer/depthBuffer it
      // discards their contents, so it has to run before anything writes a
      // fragment list -- which with capture is not until drawTransparent(),
      // since its opaque fragments go to an attachment instead.
      resizeFragmentBuffer();
      if(!capture)
        // Demote's count draws above uploaded every geometry buffer, so the
        // draws below need not repeat them. Capture uploads only the transparent
        // data there, so its opaque uploads are left to the draws and `copied`
        // is set after them instead (see below).
        copied=true;
    }
  }

  drawPoints();
  drawLines();
  drawMaterials();
  drawColors();
  drawTriangles();

  if(transparent) {
    if(ssbo)
      // The transparent buffers were uploaded by the count pass in
      // refreshBuffers(); from here on drawTransparent() must not repeat it.
      copied=true;
    drawTransparent();
  }
  Opaque=0;
}

AsyGLRender::~AsyGLRender()
{
  if (this->View) {
    glfwRendererDestroyWindow(getRenderWindow());
    glfwWindow = nullptr;
  }

  // Cleanup OpenGL resources
  for(int i=0; i<2; ++i) {
    glDeleteProgram(pixelShader[i]);
    glDeleteProgram(materialShader[i]);
    glDeleteProgram(colorShader[i]);
    glDeleteProgram(generalShader[i]);
  }
  glDeleteProgram(countShader);
  glDeleteProgram(transparentShader);
  glDeleteProgram(blendShader);
  glDeleteProgram(blendShaderBig);
  glDeleteProgram(zeroShader);
  glDeleteProgram(compressShader);
  glDeleteProgram(sum1Shader);
  glDeleteProgram(sum2Shader);
  glDeleteProgram(sum3Shader);

  if(vao) glDeleteVertexArrays(1, &vao);
  if(offsetBuffer) glDeleteBuffers(1, &offsetBuffer);
  if(indexBuffer) glDeleteBuffers(1, &indexBuffer);
  if(elementsBuffer) glDeleteBuffers(1, &elementsBuffer);
  if(countBuffer) glDeleteBuffers(1, &countBuffer);
  if(globalSumBuffer) glDeleteBuffers(1, &globalSumBuffer);
  if(fragmentBuffer) glDeleteBuffers(1, &fragmentBuffer);
  if(depthBuffer) glDeleteBuffers(1, &depthBuffer);
  if(feedbackBuffer) glDeleteBuffers(1, &feedbackBuffer);
  deleteCaptureFramebuffer();

  // Cleanup persistent vertex/index buffers from VertexBuffer instances
  for (auto& [vb, glBuf] : glBuffers) {
    if (glBuf.vertexBuffer) glDeleteBuffers(1, &glBuf.vertexBuffer);
    if (glBuf.indexBuffer) glDeleteBuffers(1, &glBuf.indexBuffer);
  }
  glBuffers.clear();
}

void AsyGLRender::render(RenderFunctionArgs const& args)
{
#if !defined(_WIN32)
  setenv("XMODIFIERS","",true);
#endif
  lastshader = -1;

  copyRenderArgs(args);

  // IBL is a runtime uniform (no shader recompilation). Re-read on every
  // render() so a new scene can turn it on or change the image (v3d.asy sets
  // settings.ibl when a V3D header names an environment image). Mirrors the
  // mode-dependent logic in AsyRender::cycleMode().
  if(mode == DRAWMODE_NORMAL)
    ibl = getSetting<bool>("ibl");

  nlights0 = nlights;  // Save original for mode restoration

  if(!initialized)
    Fitscreen=1;

  if(!(initialized && interact::interactive)) {
    antialias=settings::getSetting<Int>("antialias") > 1;

    Aspect = args.width/args.height;

    initDisplay(args.width, args.height);

    // Force a hard viewport limit to work around direct rendering bugs.
    // Alternatively, one can use -glOptions=-indirect (with a performance
    // penalty).
    {
      pair maxViewport = settings::getSetting<pair>("maxviewport");
      int maxWidth = maxViewport.getx() > 0 ? (int)ceil(maxViewport.getx()) : screenWidth;
      int maxHeight = maxViewport.gety() > 0 ? (int)ceil(maxViewport.gety()) : screenHeight;
      if(maxWidth <= 0) maxWidth = max(maxHeight, 2);
      if(maxHeight <= 0) maxHeight = max(maxWidth, 2);

      if(screenWidth <= 0) screenWidth=maxWidth;
      else screenWidth=min(screenWidth,maxWidth);
      if(screenHeight <= 0) screenHeight=maxHeight;
      else screenHeight=min(screenHeight,maxHeight);
    }
  }

  havewindow = View && threads;

  maxFragments = 0;
  clearMaterials();
  shouldUpdateBuffers=true;
  initialized=true;

#ifdef HAVE_PTHREAD
  if(threads && glfwWindow && !pthread_equal(pthread_self(),threadMgr.mainthread)) {
    // Called from asymain thread after renderer is already initialized.
    // Delegate to the render thread to avoid re-initializing and crashing.
    if(View && initializedView) {
      // Render thread is in glfwRunLoop; send message.
      hideWindow=false;
      threadMgr.messageQueue.enqueue(RendererMessage::updateRenderer);
    } else {
      // Render thread is waiting on initSignal; wake it up via handshake.
      readyAfterExport=queueExport=true;
    }
    return;
  }
  if(threads && initializedView) {
    if(View) {
      // Called from asymain thread, main thread handles rendering
      hideWindow=false;
      threadMgr.messageQueue.enqueue(RendererMessage::updateRenderer);
    } else readyAfterExport=queueExport=true;
    return;
  }
#endif

// Create GLFW window BEFORE OpenGL initialization
  if(!glfwWindow) {
    // For non-View rendering, hide the window during creation to prevent flash
    if(!View)
      glfwWindowHint(GLFW_VISIBLE, 0);
    else {
      // Enable multisampling only for visible windows (matches reference GLUT behavior)
      Int multisample = getSetting<Int>("multisample");
      if(multisample > 1)
        glfwWindowHint(GLFW_SAMPLES, multisample);
    }

    // Work around FE_INVALID in Mesa/libgallium during GL initialization.
    // Traps stay masked for the rest of window creation: everything below is
    // window system and driver code, and the only Asymptote arithmetic scales a
    // driver-reported version string (#667).
    fpu_scope scope(false);
    GLFWwindow* newWindow = glfwCreateRenderWindow(Width, Height, title.empty() ? Prefix.c_str() : title.c_str(), this);
    if(newWindow == nullptr) {
      cerr << "Failed to create GLFW window" << endl;
      exit(-1);
    }
    glfwWindow = newWindow;

    // Make context current before GLEW initialization (matching reference pattern)
    glfwMakeContextCurrent(newWindow);

    // Initialize GLEW immediately after context creation (matching reference pattern)
    glewExperimental = GL_TRUE;
    GLenum glewErr = glewInit();
    if(glewErr != GLEW_OK) {
      const char *glVer = (const char *)glGetString(GL_VERSION);
      if(glVer == NULL) {
        cerr << "GLEW initialization error: " << glewGetErrorString(glewErr) << endl;
        exit(-1);
      }
    }

    // Set swap interval based on vsync setting (0 = no vsync, 1 = vsync)
    glfwRendererSwapInterval(getSetting<bool>("vsync") ? 1 : 0);

    const char *GLSL_VERSION=(const char *)glGetString(GL_SHADING_LANGUAGE_VERSION);
    if(GLSL_VERSION)
      GLSLversion=(int) (100*atof(GLSL_VERSION)+0.5);
    if(settings::verbose > 2)
      cout << "GLSL version " << GLSL_VERSION << " (GLSLversion=" << GLSLversion << ")" << endl;

    // Check multisampling
    {
      int samples = 0;
      glGetIntegerv(GL_SAMPLES, &samples);
      if(settings::verbose > 1 && samples > 1)
        cout << "Multisampling enabled with sample width " << samples << endl;
    }
  }

  // These values are baked into the shader #defines (GPUINDEXING,
  // GPUCOMPRESS, LOCALSIZE, BLOCKSIZE), so capture them exactly once, as
  // of the first render() call (see gpuOptionsCaptured in glrender.h).
  if(!gpuOptionsCaptured) {
#if defined(HAVE_COMPUTE_SHADER)
    GPUindexing=getSetting<bool>("GPUindexing");
    GPUcompress=getSetting<bool>("GPUcompress");
#else
    GPUindexing=false;
    GPUcompress=false;
#endif

    // Initialize GPU compute parameters
    if(GPUindexing) {
      localSize = settings::getSetting<Int>("GPUlocalSize");
      checkpow2(localSize,"GPUlocalSize");
      blockSize = settings::getSetting<Int>("GPUblockSize");
      checkpow2(blockSize,"GPUblockSize");
      groupSize = localSize * blockSize;
    }
    gpuOptionsCaptured=true;
  }

  glClearColor(Background[0], Background[1],
               Background[2], Background[3]);

  if(View) {
    if(!getSetting<bool>("fitscreen"))
      Fitscreen=0;
    firstFit=true;
    fitscreen();
#ifdef HAVE_PTHREAD
    initializedView = true;
#endif
  }

  glEnable(GL_DEPTH_TEST);
  // Required for gl_PointSize written in the vertex shader to take effect;
  // without it, points rasterize at the default 1-pixel size.
  glEnable(GL_PROGRAM_POINT_SIZE);

  mode = DRAWMODE_WIREFRAME;
  cycleMode();

  ViewExport = View;


  havewindow = initialized && threads;

  // Enter main loop or export
  if(View) {
    // Process pending resize events from fitscreen() before entering the main loop,
    // so the framebuffer has reached its target size before the first frame renders.
    glfwProcessEvents(false);
    mainLoop();
  } else {
    update();
    display();
    if(threads) {
      exportHandler(0);
#ifdef HAVE_PTHREAD
      if(!pthread_equal(pthread_self(), threadMgr.mainthread))
        threadMgr.endwait(threadMgr.readySignal, threadMgr.readyLock);
#endif
    } else {
      exportHandler(0);
      quit();
    }
  }
}

// RenderCallbacks interface implementation
void AsyGLRender::onMouseButton(int button, int action, int mods)
{
    AsyRender::onMouseButton(button, action, mods);
}

void AsyGLRender::onFramebufferResize(int width, int height)
{
    AsyRender::onFramebufferResize(width, height);
}

void AsyGLRender::onScroll(double xoffset, double yoffset)
{
    AsyRender::onScroll(xoffset, yoffset);
}

void AsyGLRender::onCursorPos(double xpos, double ypos)
{
    AsyRender::onCursorPos(xpos, ypos);
}

void AsyGLRender::onKey(int key, int scancode, int action, int mods)
{
    AsyRender::onKey(key, scancode, action, mods);
}

void AsyGLRender::onWindowFocus(int focused) {}

void AsyGLRender::onClose()
{
    exitHandler(0);
}

/**
 * Swap front and back buffers (GLFW-specific implementation).
 */
void AsyGLRender::swapBuffers()
{
  fpu_scope scope(false); // Work around FE_INVALID
  glfwSwapBuffers(getRenderWindow());
}

void frustum(GLdouble left, GLdouble right, GLdouble bottom,
             GLdouble top, GLdouble nearVal, GLdouble farVal)
{
  gl->frustum(left, right, bottom, top, nearVal, farVal);
}

void ortho(GLdouble left, GLdouble right, GLdouble bottom,
           GLdouble top, GLdouble nearVal, GLdouble farVal)
{
  gl->ortho(left, right, bottom, top, nearVal, farVal);
}

void AsyGLRender::update()
{
  capzoom();
  redraw=true;
  AsyRender::update();
}

GLFWwindow* AsyGLRender::getRenderWindow() const
{
  return glfwWindow;
}

void AsyGLRender::exportHandler(int)
{
  readyAfterExport=true;
  Export(0);
}

void AsyGLRender::reshape(int width, int height)
{
  // Call base class to handle dimension updates and projection
  AsyRender::reshape(width, height);

  // OpenGL-specific: update viewport and mark SSBO for reinitialization
  glViewport(0, 0, Width, Height);
  if(ssbo)
    initSSBO = true;
  // The capture attachment is sized to the drawing buffer, so a resize drops
  // it; the next mixed frame builds it again at the new size. The probed format
  // stays valid (it was chosen at 1x1), so only the objects go.
  deleteCaptureFramebuffer();
}

} // namespace camp

#endif // HAVE_GL
