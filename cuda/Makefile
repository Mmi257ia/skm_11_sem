CC = mpicc
CFLAGS = -O3 -g -Wall -fopenmp
LDLIBS = -lm -fopenmp

NVCC = nvcc
HOST_COMPILER = mpic++  # because CUDA is C++
ARCH = sm_60
NVCCFLAGS = -O3 -arch $(ARCH) -ccbin $(HOST_COMPILER) -Xcompiler -Wall

main: main.o kernels.o
	$(NVCC) $(NVCCFLAGS) kernels.o main.o -o $@ -lgomp

kernels.o: kernels.cu main.h
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

main.c: main.h

clean:
	rm -rf *.o main

.PHONY: clean
