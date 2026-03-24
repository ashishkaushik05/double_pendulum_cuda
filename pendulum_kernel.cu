#include "pendulum_kernel.cuh"
#include "colormap.cuh"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

// ── Double pendulum equations of motion ──────────────────────────────
__device__ void derivatives(
    float t1, float w1, float t2, float w2,
    float l1, float l2, float m1, float m2,
    float* dt1, float* dw1, float* dt2, float* dw2)
{
    const float g = 9.81f;
    float delta = t2 - t1;
    float sd = __sinf(delta), cd = __cosf(delta);

    float denom1 = (m1 + m2) * l1 - m2 * l1 * cd * cd;
    float denom2 = (l2 / l1) * denom1;

    *dt1 = w1;
    *dt2 = w2;

    *dw1 = ( m2 * l1 * w1 * w1 * sd * cd
           + m2 * g * __sinf(t2) * cd
           + m2 * l2 * w2 * w2 * sd
           - (m1 + m2) * g * __sinf(t1) ) / denom1;

    *dw2 = ( -m2 * l2 * w2 * w2 * sd * cd
           + (m1 + m2) * (g * __sinf(t1) * cd
           - l1 * w1 * w1 * sd
           - g * __sinf(t2)) ) / denom2;
}

// ── RK4 integrator step ──────────────────────────────────────────────
__device__ void rk4_step(
    float* t1, float* w1, float* t2, float* w2,
    float dt, float l1, float l2, float m1, float m2)
{
    float k1[4], k2[4], k3[4], k4[4];

    // k1
    derivatives(*t1, *w1, *t2, *w2, l1, l2, m1, m2,
                &k1[0], &k1[1], &k1[2], &k1[3]);

    // k2
    derivatives(*t1 + 0.5f * dt * k1[0], *w1 + 0.5f * dt * k1[1],
                *t2 + 0.5f * dt * k1[2], *w2 + 0.5f * dt * k1[3],
                l1, l2, m1, m2,
                &k2[0], &k2[1], &k2[2], &k2[3]);

    // k3
    derivatives(*t1 + 0.5f * dt * k2[0], *w1 + 0.5f * dt * k2[1],
                *t2 + 0.5f * dt * k2[2], *w2 + 0.5f * dt * k2[3],
                l1, l2, m1, m2,
                &k3[0], &k3[1], &k3[2], &k3[3]);

    // k4
    derivatives(*t1 + dt * k3[0], *w1 + dt * k3[1],
                *t2 + dt * k3[2], *w2 + dt * k3[3],
                l1, l2, m1, m2,
                &k4[0], &k4[1], &k4[2], &k4[3]);

    // Update state
    *t1 += dt / 6.0f * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]);
    *w1 += dt / 6.0f * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]);
    *t2 += dt / 6.0f * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]);
    *w2 += dt / 6.0f * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]);
}

// ── Initialize pendulum states ─────────────────────────────────────────
__global__ void init_pendulums_kernel(
    float* t1, float* w1, float* t2, float* w2,
    int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;

    // Derive starting angles centered on [-pi, pi] for the fractal diamond
    t1[idx] = (((float)x / (width - 1))  * 2.0f - 1.0f) * M_PI;
    t2[idx] = (((float)y / (height - 1)) * 2.0f - 1.0f) * M_PI;
    w1[idx] = 0.0f;
    w2[idx] = 0.0f;
}

// ── Advance pendulums and generate output colors ─────────────────────
__global__ void step_pendulums_kernel(
    uint8_t* output,
    float*   t1_arr,
    float*   w1_arr,
    float*   t2_arr,
    float*   w2_arr,
    int      width,
    int      height,
    int      steps_per_frame,
    float    dt,
    float    l1,
    float    l2,
    float    m1,
    float    m2)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int state_idx = y * width + x;

    // Load state into local registers
    float theta1 = t1_arr[state_idx];
    float omega1 = w1_arr[state_idx];
    float theta2 = t2_arr[state_idx];
    float omega2 = w2_arr[state_idx];

    // Evolve state
    for (int i = 0; i < steps_per_frame; i++) {
        rk4_step(&theta1, &omega1, &theta2, &omega2,
                 dt, l1, l2, m1, m2);
    }

    // Save state back to global memory
    t1_arr[state_idx] = theta1;
    w1_arr[state_idx] = omega1;
    t2_arr[state_idx] = theta2;
    w2_arr[state_idx] = omega2;

    // Normalize angles to [0, 2π] for color mapping
    float h = fmodf(theta1, 2.0f * M_PI);
    float s = fmodf(theta2, 2.0f * M_PI);
    if (h < 0) h += 2.0f * M_PI;
    if (s < 0) s += 2.0f * M_PI;
    h /= (2.0f * M_PI);
    s /= (2.0f * M_PI);

    uint8_t r, g, b;
    hsv_to_rgb(h, s, 1.0f, &r, &g, &b);

    int pixel_idx = state_idx * 3;
    output[pixel_idx + 0] = r;
    output[pixel_idx + 1] = g;
    output[pixel_idx + 2] = b;
}
