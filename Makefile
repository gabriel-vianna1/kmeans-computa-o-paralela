# Compilador C: por padrao gcc. Pode ser trocado pela linha de comando ou variavel
# de ambiente, por exemplo no Mac (gcc do Homebrew):  make omp CC=gcc-15
ifeq ($(origin CC),default)
CC = gcc
endif
CFLAGS = -O3 -Wall -fopenmp
NVCC = nvcc
NVFLAGS = -O3 -arch=sm_75

all: seq omp

# -fopenmp na sequencial so serve para o relogio omp_get_wtime() (nao ha #pragma)
seq: kmeans_seq.c
	$(CC) $(CFLAGS) -o kmeans_seq kmeans_seq.c -lm

omp: kmeans_omp.c
	$(CC) $(CFLAGS) -o kmeans_omp kmeans_omp.c -lm

# so funciona onde ha nvcc (Colab)
cuda: kmeans_cuda.cu
	$(NVCC) $(NVFLAGS) -o kmeans_cuda kmeans_cuda.cu

clean:
	rm -f kmeans_seq kmeans_omp kmeans_cuda kmeans_seq.exe kmeans_omp.exe

.PHONY: all seq omp cuda clean
