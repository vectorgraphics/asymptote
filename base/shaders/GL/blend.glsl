layout(binding=0, std430) buffer offsetBuffer
{
  uint offset[];
};

layout(binding=2, std430) buffer countBuffer
{
  uint maxDepth;
  uint count[];
};

layout(binding=4, std430) buffer fragmentBuffer
{
  vec4 fragment[];
};

layout(binding=5, std430) buffer depthBuffer
{
  float depth[];
};

#ifdef OPAQUECAPTURE
// The captured opaque base reaches this pass as the color attachment of the
// offscreen framebuffer a mixed frame is rendered into. rgb is the linear
// color of the nearest opaque fragment at the pixel and alpha carries its
// gl_FragCoord.z; alpha==0 is the "no opaque geometry here" sentinel, because
// the attachment is cleared to zero by glClear at the start of every frame.
// Opaque fragments always have linearColor.a == 1 (anything with alpha < 1 is
// in the transparent list), so the base color is rebuilt with a = 1 and
// nothing is lost.
uniform sampler2D capTex;
#endif

#ifdef GPUCOMPRESS
layout(binding=1, std430) buffer indexBuffer
{
  uint index[];
};
#define INDEX(pixel) index[pixel]
#define COUNT(pixel) index[pixel]
#else
#define INDEX(pixel) pixel
#define COUNT(pixel) count[pixel]
#endif

#ifdef OPAQUECAPTURE
// The capture attachment never reaches the window by itself, so this pass
// is the only thing that can write a pixel -- an empty one still has to be
// written with its base below. Vulkan can skip it because its subpass 0
// carries a second, visible color attachment beside the capture; without
// one, discarding here would leave the clear color showing through wherever
// no transparent fragment landed.
#define SKIP_EMPTY_PIXEL /* falls through to the base write below */
#else
#define SKIP_EMPTY_PIXEL discard
#endif

out vec4 outColor;

uniform uint width;
uniform vec4 background;

// sRGB (perceptual) output; set at runtime, so no recompilation is needed
// when the setting changes (true = convert, false = output linear)
uniform bool srgb;

const float gamma=2.2;
const float invGamma=1.0/gamma;

vec3 linearToPerceptual(vec3 inColor)
{
  return pow(inColor, vec3(invGamma));
}

vec4 blend(vec4 outColor, vec4 color)
{
  // Source-over onto the accumulated pixel: mix blends the rgb, while the alpha
  // accumulates transmittance, each fragment attenuating what lies behind it.
  return vec4(mix(outColor.rgb,color.rgb,color.a),
              color.a + outColor.a*(1.0-color.a));
}

void main()
{
  uint pixel=uint(gl_FragCoord.y)*width+uint(gl_FragCoord.x);
#ifdef OPAQUECAPTURE
  // texelFetch rather than texture(): the capture is a per-pixel table, and
  // filtering would mix a neighbor's base color *and* its depth into this
  // pixel. gl_FragCoord is already in the space the attachment was rasterised
  // in, so no conversion is needed. Deriving coordinates from `pixel` would
  // mean dividing by `width`, which is an SSBO indexing stride rather than a
  // statement of where a fragment landed, and coupling the two would break
  // silently if they ever came apart.
  vec4 cap=texelFetch(capTex,ivec2(gl_FragCoord.xy),0);
  float OpaqueDepth=cap.a;
  vec4 opaqueBase=vec4(cap.rgb,1.0);
#else
  // Demotion: every opaque fragment is already in the PSI lists, so there
  // is no separate opaque base to composite over and no opaque depth to skip
  // against.
  float OpaqueDepth=0.0;
  vec4 opaqueBase=background;
#endif
  uint element=INDEX(pixel);

#ifdef GPUCOMPRESS
  if(element == 0u) {
    SKIP_EMPTY_PIXEL;
  }
#endif

#ifdef GPUINDEXING
  uint listIndex=offset[element];
  uint size=offset[element+1u]-listIndex;
#else
  uint size=count[element];
#endif

#ifndef GPUCOMPRESS
  if(size == 0u) {
    SKIP_EMPTY_PIXEL;
  }
#endif

  outColor=OpaqueDepth != 0.0 ? opaqueBase : background;

#ifndef GPUINDEXING
  uint listIndex=offset[element]-size;
#endif

  uint k=0u;
  if(OpaqueDepth != 0.0)
    while(k < size && depth[listIndex+k] >= OpaqueDepth)
      ++k;

  uint n=size-k;

  // Sort the fragments with respect to descending depth
  if(n <= ARRAYSIZE) {
    if(n == 1u)
      outColor=blend(outColor,fragment[listIndex+k]);
    else if(n > 0u) {
      struct element {
        uint index;
        float depth;
      };

      element E[ARRAYSIZE];
      E[0u]=element(k,depth[listIndex+k]);
      uint i=1u;
      while(++k < size) {
        float d=depth[listIndex+k];
        if(OpaqueDepth != 0.0) {
          while(k < size && d >= OpaqueDepth) {
            ++k;
            d=depth[listIndex+k];
          }
          if(k == size) break;
        }
        uint j=i;
        while(j > 0u && d > E[j-1u].depth) {
          E[j]=E[j-1u];
          --j;
        }
        E[j]=element(k,d);
        ++i;
      }
      for(uint j=0u; j < i; ++j)
        outColor=blend(outColor,fragment[listIndex+E[j].index]);
    }
  } else {
    for(uint i=k+1u; i < size; i++) {
      vec4 temp=fragment[listIndex+i];
      float d=depth[listIndex+i];
      uint j=i;
      while(j > 0u && d > depth[listIndex+j-1u]) {
        fragment[listIndex+j]=fragment[listIndex+j-1u];
        depth[listIndex+j]=depth[listIndex+j-1u];
        --j;
      }
      fragment[listIndex+j]=temp;
      depth[listIndex+j]=d;
    }

    uint stop=listIndex+size;
    if(OpaqueDepth == 0.0)
      for(uint i=listIndex+k; i < stop; i++)
        outColor=blend(outColor,fragment[i]);
    else {
      for(uint i=listIndex+k; i < stop; i++) {
        if(depth[i] < OpaqueDepth)
          outColor=blend(outColor,fragment[i]);
      }
    }
  }

  // Match the fragment shader: the blended color is linear, convert to
  // perceptual if sRGB output is requested
  if(srgb) {
    vec3 perceptualColor=linearToPerceptual(outColor.rgb);
    outColor=vec4(perceptualColor,outColor.a);
  }

  COUNT(pixel)=0u;
}
