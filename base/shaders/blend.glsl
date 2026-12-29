
layout(binding = 3, std430) buffer CountBuffer
{
  uint maxDepth;
  uint count[];
};

layout(binding = 4, std430) buffer OffsetBuffer
{
  uint offset[];
};

layout(binding = 5, std430) buffer FragmentBuffer
{
  vec4 fragment[];
};

layout(binding = 6, std430) buffer DepthBuffer
{
  float depth[];
};

// The captured opaque base reaches this pass as a framebuffer input
// attachment.  rgb is the linear color of the nearest opaque fragment at the
// pixel and alpha carries its gl_FragCoord.z; alpha==0 is the "no opaque
// geometry here" sentinel, because the attachment is cleared to zero by its
// loadOp at the start of every frame.  Opaque fragments always have
// linearColor.a == 1 (anything with alpha < 1 is in the transparent list), so
// the base color is rebuilt with a = 1 and nothing is lost.
layout(input_attachment_index = 0, binding = 14) uniform subpassInput opaqueCapture;

#ifdef GPUCOMPRESS
layout(binding=9, std430) buffer indexBuffer
{
  uint index[];
};
#define INDEX(pixel) index[pixel]
#define COUNT(pixel) index[pixel]
#else
#define INDEX(pixel) pixel
#define COUNT(pixel) count[pixel]
#endif

layout(push_constant) uniform PushConstants
{
  uvec4 constants;
  // constants[0] = nlights
  // constants[1] = width
  vec4 background;
} push;

layout(location = 0) out vec4 outColor;

vec4 blend(vec4 outColor, vec4 color)
{
  // Source-over onto the accumulated pixel: mix blends the rgb, while the alpha
  // accumulates transmittance, each fragment attenuating what lies behind it.
  return vec4(mix(outColor.rgb,color.rgb,color.a),
              color.a + outColor.a*(1.0-color.a));
}

const float gamma=2.2;
const float invGamma=1.0/gamma;

vec3 linearToPerceptual(vec3 inColor)
{
  return pow(inColor, vec3(invGamma));
}

void main()
{
  uint pixel=uint(gl_FragCoord.y)*push.constants[1]+uint(gl_FragCoord.x);
  // subpassLoad has to run in uniform control flow, so the capture is read
  // once here at the very top of main and reused everywhere below.
  // Everything after this point branches on per-pixel values, which would be
  // illegal there.
  vec4 cap=subpassLoad(opaqueCapture);
  float OpaqueDepth=cap.a;
  vec4 opaqueBase=vec4(cap.rgb,1.0);
  uint element=INDEX(pixel);

#ifdef GPUCOMPRESS
  if(element == 0u) {
    discard;
  }
#endif

  uint listIndex=offset[element];
  uint size=offset[element+1u]-listIndex;

#ifndef GPUCOMPRESS
  if(size == 0u) {
    discard;
  }
#endif

  outColor=OpaqueDepth != 0.0 ? opaqueBase : push.background;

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

  // Before we pass to post-processing, convert the color into perceptual
  // (sRGB) space if the sRGB flag (push.constants[3] bit 1) or the FXAA flag
  // (bit 3) is set, since we blended the colors using linear values
  if((push.constants[3] & (2u | 8u)) != 0u) {
    vec3 perceptualColor=linearToPerceptual(outColor.rgb);
    outColor = vec4(perceptualColor, outColor.a);
  }

  COUNT(pixel)=0u;
}
