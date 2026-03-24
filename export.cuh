#ifndef EXPORT_CUH
#define EXPORT_CUH

#include <cstdint>

// Copy GPU output buffer to CPU and save as PNG
void exportPNG(const char* filename, uint8_t* d_output, int width, int height);

#endif // EXPORT_CUH
