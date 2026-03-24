#ifndef COLORMAP_CUH
#define COLORMAP_CUH

#include <cstdint>

// HSV to RGB conversion (all inputs in [0, 1])
// Writes clamped uint8_t values to r, g, b
__device__ __forceinline__
void hsv_to_rgb(float h, float s, float v,
                uint8_t* r, uint8_t* g, uint8_t* b)
{
    float c = v * s;
    float hp = h * 6.0f;               // sector [0, 6)
    float x = c * (1.0f - fabsf(fmodf(hp, 2.0f) - 1.0f));
    float m = v - c;

    float rf, gf, bf;

    if      (hp < 1.0f) { rf = c; gf = x; bf = 0; }
    else if (hp < 2.0f) { rf = x; gf = c; bf = 0; }
    else if (hp < 3.0f) { rf = 0; gf = c; bf = x; }
    else if (hp < 4.0f) { rf = 0; gf = x; bf = c; }
    else if (hp < 5.0f) { rf = x; gf = 0; bf = c; }
    else                { rf = c; gf = 0; bf = x; }

    *r = (uint8_t)fminf((rf + m) * 255.0f + 0.5f, 255.0f);
    *g = (uint8_t)fminf((gf + m) * 255.0f + 0.5f, 255.0f);
    *b = (uint8_t)fminf((bf + m) * 255.0f + 0.5f, 255.0f);
}

#endif // COLORMAP_CUH
