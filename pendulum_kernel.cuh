#ifndef PENDULUM_KERNEL_CUH
#define PENDULUM_KERNEL_CUH

#include <cstdint>

// Double pendulum equations of motion (device-only)
__device__ void derivatives(
    float t1, float w1, float t2, float w2,
    float l1, float l2, float m1, float m2,
    float* dt1, float* dw1, float* dt2, float* dw2);

// Single RK4 integration step (device-only)
__device__ void rk4_step(
    float* t1, float* w1, float* t2, float* w2,
    float dt, float l1, float l2, float m1, float m2);

// Initialize pendulums with starting angles based on pixel coordinates
__global__ void init_pendulums_kernel(
    float* t1, float* w1, float* t2, float* w2,
    int width, int height
);

// Advance pendulums and update output RGB buffer
__global__ void step_pendulums_kernel(
    uint8_t* output,    // device buffer: width * height * 3 bytes (RGB)
    float*   t1,        // device array: width * height floats
    float*   w1,        
    float*   t2,        
    float*   w2,        
    int      width,     
    int      height,    
    int      steps_per_frame,
    float    dt,        
    float    l1,        
    float    l2,        
    float    m1,        
    float    m2         
);

#endif // PENDULUM_KERNEL_CUH
