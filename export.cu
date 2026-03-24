#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"
#include "export.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                    \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while(0)

void exportPNG(const char* filename, uint8_t* d_output, int width, int height)
{
    size_t size = (size_t)width * height * 3;

    // Allocate CPU buffer
    uint8_t* h_output = (uint8_t*)malloc(size);
    if (!h_output) {
        fprintf(stderr, "Failed to allocate CPU buffer for PNG export\n");
        return;
    }

    // Copy GPU result to CPU
    CUDA_CHECK(cudaMemcpy(h_output, d_output, size, cudaMemcpyDeviceToHost));

    // Write PNG
    if (!stbi_write_png(filename, width, height, 3, h_output, width * 3)) {
        fprintf(stderr, "Failed to write PNG file: %s\n", filename);
    } else {
        printf("Saved to %s\n", filename);
    }

    free(h_output);
}
