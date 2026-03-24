NVCC     = nvcc
CFLAGS   = -O3 --use_fast_math -std=c++14 -D__builtin_ia32_ldtilecfg= -D__builtin_ia32_sttilecfg=
LDFLAGS  = -lSDL2 -lGL -lGLEW
TARGET   = pendulum_sim
SRCS     = main.cu pendulum_kernel.cu render.cu export.cu

all:
	$(NVCC) $(CFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
