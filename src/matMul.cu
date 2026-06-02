#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define TILE 16

// ── Kernel NAÏVE (sin shared memory) ──────────────────────────
__global__ void matMulNaive(const float *A, const float *B,
                             float *C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++)
            sum += A[row*N + k] * B[k*N + col];
        C[row*N + col] = sum;
    }
}

// ── Kernel TILED (con shared memory) ──────────────────────────
__global__ void matMulTiled(const float *A, const float *B,
                             float *C, int N) {
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;

    for (int t = 0; t < (N + TILE - 1) / TILE; t++) {
        // Cargar tile de A en shared memory
        if (row < N && t*TILE + threadIdx.x < N)
            sA[threadIdx.y][threadIdx.x] = A[row*N + t*TILE + threadIdx.x];
        else
            sA[threadIdx.y][threadIdx.x] = 0.0f;

        // Cargar tile de B en shared memory
        if (col < N && t*TILE + threadIdx.y < N)
            sB[threadIdx.y][threadIdx.x] = B[(t*TILE + threadIdx.y)*N + col];
        else
            sB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE; k++)
            sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];

        __syncthreads();
    }

    if (row < N && col < N) C[row*N + col] = sum;
}

// ── CPU referencia ─────────────────────────────────────────────
void matMulCPU(const float *A, const float *B, float *C, int N) {
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float s = 0.0f;
            for (int k = 0; k < N; k++)
                s += A[i*N+k] * B[k*N+j];
            C[i*N+j] = s;
        }
}

// ── Benchmark para un tamaño N ─────────────────────────────────
void benchmark(int N) {
    size_t bytes = (size_t)N * N * sizeof(float);

    float *h_A   = (float*)malloc(bytes);
    float *h_B   = (float*)malloc(bytes);
    float *h_C_cpu   = (float*)malloc(bytes);
    float *h_C_naive = (float*)malloc(bytes);
    float *h_C_tiled = (float*)malloc(bytes);

    // Inicializar matrices
    for (int i = 0; i < N*N; i++) {
        h_A[i] = (float)(i % 7) * 0.1f;
        h_B[i] = (float)(i % 5) * 0.2f;
    }

    // CPU
    clock_t t0 = clock();
    matMulCPU(h_A, h_B, h_C_cpu, N);
    double cpu_ms = (double)(clock()-t0)/CLOCKS_PER_SEC*1000.0;

    // Memoria GPU
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);
    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    dim3 block(TILE, TILE);
    dim3 grid((N+TILE-1)/TILE, (N+TILE-1)/TILE);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float naive_ms = 0, tiled_ms = 0;

    // Naïve
    cudaEventRecord(start);
    matMulNaive<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&naive_ms, start, stop);
    cudaMemcpy(h_C_naive, d_C, bytes, cudaMemcpyDeviceToHost);

    // Tiled
    cudaEventRecord(start);
    matMulTiled<<<grid, block>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&tiled_ms, start, stop);
    cudaMemcpy(h_C_tiled, d_C, bytes, cudaMemcpyDeviceToHost);

    // Verificar errores vs CPU
    int errors_naive = 0, errors_tiled = 0;
    for (int i = 0; i < N*N; i++) {
        if (fabsf(h_C_naive[i] - h_C_cpu[i]) > 1e-3f) errors_naive++;
        if (fabsf(h_C_tiled[i] - h_C_cpu[i]) > 1e-3f) errors_tiled++;
    }

    printf("=== N = %d ===\n", N);
    printf("CPU:        %.2f ms\n", cpu_ms);
    printf("GPU Naive:  %.2f ms  (errores: %d)\n", naive_ms, errors_naive);
    printf("GPU Tiled:  %.2f ms  (errores: %d)\n", tiled_ms, errors_tiled);
    printf("Speedup Tiled vs Naive: %.2fx\n\n", naive_ms / tiled_ms);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C_cpu);
    free(h_C_naive); free(h_C_tiled);
}

int main() {
    benchmark(512);
    benchmark(1024);
    return 0;
}
