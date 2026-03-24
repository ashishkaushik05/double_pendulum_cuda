#ifndef RENDER_CUH
#define RENDER_CUH

#include <GL/glew.h>
#include <cuda_gl_interop.h>

// Initialize OpenGL PBO, texture, and register with CUDA
void initGL(int width, int height,
            GLuint* pbo, GLuint* texture,
            cudaGraphicsResource** cuda_pbo);

// Upload PBO to texture and draw a fullscreen quad
void renderTexture(GLuint pbo, GLuint texture, int width, int height);

// Unregister CUDA resource, delete PBO and texture
void cleanupGL(GLuint pbo, GLuint texture, cudaGraphicsResource* cuda_pbo);

#endif // RENDER_CUH
