#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <SDL2/SDL.h>
#include <GL/glew.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include "pendulum_kernel.cuh"
#include "render.cuh"
#include "export.cuh"

// ── Error-checking macro ─────────────────────────────────────────────
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err = (call);                                             \
        if (err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                    \
                    __FILE__, __LINE__, cudaGetErrorString(err));             \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while(0)

// ── Simulation parameters with defaults ──────────────────────────────
// ── Simulation parameters with defaults ──────────────────────────────
struct SimParams {
    int   width  = 1024;
    int   height = 1024;
    int   steps_per_frame = 50;
    float max_time = 40.0f;     // Total simulation time in seconds (0 = infinite)
    float dt     = 0.01f;
    float l1     = 1.0f;
    float l2     = 1.0f;
    float m1     = 1.0f;
    float m2     = 1.0f;
    char  output[256] = "output.png";
};

// ── CLI argument parser ──────────────────────────────────────────────
static void parse_args(int argc, char** argv, SimParams& p)
{
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--width") == 0 && i + 1 < argc)
            p.width = atoi(argv[++i]);
        else if (strcmp(argv[i], "--height") == 0 && i + 1 < argc)
            p.height = atoi(argv[++i]);
        else if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc)
            p.steps_per_frame = atoi(argv[++i]);
        else if (strcmp(argv[i], "--time") == 0 && i + 1 < argc)
            p.max_time = atof(argv[++i]);
        else if (strcmp(argv[i], "--dt") == 0 && i + 1 < argc)
            p.dt = atof(argv[++i]);
        else if (strcmp(argv[i], "--l1") == 0 && i + 1 < argc)
            p.l1 = atof(argv[++i]);
        else if (strcmp(argv[i], "--l2") == 0 && i + 1 < argc)
            p.l2 = atof(argv[++i]);
        else if (strcmp(argv[i], "--m1") == 0 && i + 1 < argc)
            p.m1 = atof(argv[++i]);
        else if (strcmp(argv[i], "--m2") == 0 && i + 1 < argc)
            p.m2 = atof(argv[++i]);
        else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            strncpy(p.output, argv[++i], sizeof(p.output) - 1);
            p.output[sizeof(p.output) - 1] = '\0';
        }
        else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            fprintf(stderr,
                "Usage: %s [--width W] [--height H] [--steps N] [--time S] [--dt T]\n"
                "         [--l1 L] [--l2 L] [--m1 M] [--m2 M] [--output FILE]\n",
                argv[0]);
            exit(EXIT_FAILURE);
        }
    }
}

// ── main ─────────────────────────────────────────────────────────────
int main(int argc, char** argv)
{
    SimParams params;
    parse_args(argc, argv, params);

    printf("Double Pendulum Phase Space Visualizer (Live)\n");
    printf("  Resolution : %d × %d (%d pixels)\n",
           params.width, params.height, params.width * params.height);
    printf("  Sim Time   : %.1f seconds total target\n", params.max_time);
    printf("  Steps/frame: %d\n", params.steps_per_frame);
    printf("  dt         : %.4f s\n", params.dt);
    printf("  Arms       : l1=%.2f  l2=%.2f\n", params.l1, params.l2);
    printf("  Masses     : m1=%.2f  m2=%.2f\n", params.m1, params.m2);
    printf("  Output     : %s\n\n", params.output);

    // ── CUDA device check ────────────────────────────────────────────
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        fprintf(stderr, "Error: No CUDA-capable GPU detected.\n");
        return EXIT_FAILURE;
    }

    size_t pixel_count = (size_t)params.width * params.height;
    size_t requiredMem = pixel_count * 3 + pixel_count * sizeof(float) * 4;

    // Check VRAM
    size_t freeMem = 0, totalMem = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeMem, &totalMem));
    printf("GPU VRAM: %.1f MB free / %.1f MB total\n",
           freeMem / (1024.0 * 1024.0), totalMem / (1024.0 * 1024.0));
    printf("Required buffers: %.1f MB\n\n", requiredMem / (1024.0 * 1024.0));

    // ── Allocate device state arrays ─────────────────────────────────
    float *d_t1, *d_w1, *d_t2, *d_w2;
    CUDA_CHECK(cudaMalloc((void**)&d_t1, pixel_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_w1, pixel_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_t2, pixel_count * sizeof(float)));
    CUDA_CHECK(cudaMalloc((void**)&d_w2, pixel_count * sizeof(float)));

    // ── SDL2 + OpenGL init ───────────────────────────────────────────
    if (SDL_Init(SDL_INIT_VIDEO) != 0) {
        fprintf(stderr, "SDL_Init failed: %s\n", SDL_GetError());
        return EXIT_FAILURE;
    }

    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 1);

    SDL_Window* window = SDL_CreateWindow(
        "Double Pendulum Phase Space (Live Building)",
        SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
        params.width, params.height,
        SDL_WINDOW_OPENGL | SDL_WINDOW_SHOWN);

    if (!window) {
        fprintf(stderr, "SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return EXIT_FAILURE;
    }

    SDL_GLContext gl_context = SDL_GL_CreateContext(window);
    if (!gl_context) {
        fprintf(stderr, "SDL_GL_CreateContext failed: %s\n", SDL_GetError());
        SDL_DestroyWindow(window);
        SDL_Quit();
        return EXIT_FAILURE;
    }

    GLenum glew_err = glewInit();
    if (glew_err != GLEW_OK) {
        fprintf(stderr, "glewInit failed: %s\n", glewGetErrorString(glew_err));
        SDL_GL_DeleteContext(gl_context);
        SDL_DestroyWindow(window);
        SDL_Quit();
        return EXIT_FAILURE;
    }

    // ── GL setup ─────────────────────────────────────────────────────
    GLuint pbo = 0, texture = 0;
    cudaGraphicsResource* cuda_pbo = nullptr;
    initGL(params.width, params.height, &pbo, &texture, &cuda_pbo);

    // ── Initialize Simulation ────────────────────────────────────────
    printf("Initializing pendulums...\n");
    fflush(stdout);

    dim3 block(16, 16);
    dim3 grid((params.width  + 15) / 16,
              (params.height + 15) / 16);

    // Set initial configuration
    init_pendulums_kernel<<<grid, block>>>(d_t1, d_w1, d_t2, d_w2, params.width, params.height);
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Starting live render loop.\n");
    printf("  Press S to save PNG, ESC to exit, SPACE to pause/resume.\n");
    printf("  Click anywhere on the simulation to see exact phase space coordinates!\n\n");

    // ── Event loop ───────────────────────────────────────────────────
    bool running = true;
    uint8_t* d_output = nullptr;
    size_t mappedSize = 0;

    int current_step = 0;
    int target_total_steps = (params.max_time > 0.0f) ? (int)(params.max_time / params.dt) : 0;
    bool finished_target = false;
    bool paused = false;

    while (running) {
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            switch (event.type) {
            case SDL_QUIT:
                running = false;
                break;
            case SDL_MOUSEBUTTONDOWN:
                if (event.button.button == SDL_BUTTON_LEFT) {
                    int sdl_x = event.button.x;
                    int sdl_y = event.button.y;
                    
                    // Convert SDL coordinates (y-down) to CUDA coordinates (y-up matches our GL projection)
                    int cuda_x = sdl_x;
                    int cuda_y = params.height - 1 - sdl_y;

                    // Bounds check just in case
                    if (cuda_x >= 0 && cuda_x < params.width && cuda_y >= 0 && cuda_y < params.height) {
                        float theta1_init = (((float)cuda_x / (params.width - 1))  * 2.0f - 1.0f) * M_PI;
                        float theta2_init = (((float)cuda_y / (params.height - 1)) * 2.0f - 1.0f) * M_PI;
                        
                        float t1_deg = theta1_init * 180.0f / M_PI;
                        float t2_deg = theta2_init * 180.0f / M_PI;

                        int idx = cuda_y * params.width + cuda_x;
                        float cur_t1 = 0, cur_w1 = 0, cur_t2 = 0, cur_w2 = 0;
                        
                        // Fetch live data directly from VRAM
                        CUDA_CHECK(cudaMemcpy(&cur_t1, d_t1 + idx, sizeof(float), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&cur_w1, d_w1 + idx, sizeof(float), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&cur_t2, d_t2 + idx, sizeof(float), cudaMemcpyDeviceToHost));
                        CUDA_CHECK(cudaMemcpy(&cur_w2, d_w2 + idx, sizeof(float), cudaMemcpyDeviceToHost));

                        printf(">>> Clicked Position: (%d, %d)\n", cuda_x, cuda_y);
                        printf("    Initial Phase Space : theta1 = %6.1f°, theta2 = %6.1f°\n", t1_deg, t2_deg);
                        printf("    Current Live State  : theta1 = %6.1f°, omega1 = %6.2f rad/s\n", cur_t1 * 180.0f / M_PI, cur_w1);
                        printf("                          theta2 = %6.1f°, omega2 = %6.2f rad/s\n\n", cur_t2 * 180.0f / M_PI, cur_w2);
                    }
                }
                break;
            case SDL_KEYDOWN:
                if (event.key.keysym.sym == SDLK_ESCAPE) {
                    running = false;
                } else if (event.key.keysym.sym == SDLK_SPACE) {
                    paused = !paused;
                    if (paused) {
                        printf("Simulation PAUSED.\n");
                    } else {
                        printf("Simulation RESUMED.\n");
                    }
                } else if (event.key.keysym.sym == SDLK_s) {
                    CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_pbo));
                    CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(
                        (void**)&d_output, &mappedSize, cuda_pbo));
                    exportPNG(params.output, d_output,
                              params.width, params.height);
                    CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_pbo));
                }
                break;
            }
        }

        // Live compute step
        int steps_to_run = 0;
        if (!finished_target && !paused) {
            steps_to_run = params.steps_per_frame;
            if (target_total_steps > 0) {
                int rem = target_total_steps - current_step;
                steps_to_run = (steps_to_run < rem) ? steps_to_run : rem;
            }
        }

        if (steps_to_run > 0) {
            CUDA_CHECK(cudaGraphicsMapResources(1, &cuda_pbo));
            CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(
                (void**)&d_output, &mappedSize, cuda_pbo));

            step_pendulums_kernel<<<grid, block>>>(
                d_output, d_t1, d_w1, d_t2, d_w2,
                params.width, params.height,
                steps_to_run, params.dt,
                params.l1, params.l2, params.m1, params.m2);

            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGraphicsUnmapResources(1, &cuda_pbo));

            current_step += steps_to_run;

            if (target_total_steps > 0 && current_step >= target_total_steps) {
                printf("Target simulation time (%.1fs) reached. Image frozen!\n", params.max_time);
                finished_target = true;
            }
        }

        // Render texture to screen
        glClear(GL_COLOR_BUFFER_BIT);
        renderTexture(pbo, texture, params.width, params.height);
        SDL_GL_SwapWindow(window);

        SDL_Delay(16);  // ~60 FPS cap
    }

    // ── Cleanup ──────────────────────────────────────────────────────
    cleanupGL(pbo, texture, cuda_pbo);
    CUDA_CHECK(cudaFree(d_t1));
    CUDA_CHECK(cudaFree(d_w1));
    CUDA_CHECK(cudaFree(d_t2));
    CUDA_CHECK(cudaFree(d_w2));
    
    SDL_GL_DeleteContext(gl_context);
    SDL_DestroyWindow(window);
    SDL_Quit();

    printf("Exited cleanly.\n");
    return 0;
}
