NVCC = nvcc
NVCCFLAGS = -O3 -Xcompiler -Wall

CC = mpicc
CFLAGS = -O3 -g -Wall -fopenmp
LDLIBS = -lm -fopenmp -lcudart

main: main.o kernels.o
	$(NVCC) kernels.o main.o -o $@ -I/usr/lib/x86_64-linux-gnu/openmpi/include -I/usr/lib/x86_64-linux-gnu/openmpi/include/openmpi -L/usr/lib/x86_64-linux-gnu/openmpi/lib -lmpi -lgomp

kernels.o: kernels.cu main.h
	$(NVCC) $(NVCCFLAGS) -c -o $@ $<

main.c: main.h

clean:
	rm -rf *.o main

.PHONY: clean
