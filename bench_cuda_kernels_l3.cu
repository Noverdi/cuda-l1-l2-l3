#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>

// Makro untuk memeriksa error pada setiap pemanggilan fungsi CUDA
#define CHECK(call) { \
    const cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("Error: %s:%d, reason: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

// Ukuran ubin (tile) untuk optimasi shared memory
#define TILE_SIZE 16

// Kernel L3: Perkalian Matriks-Matriks (C = A * B) menggunakan Tiling
__global__ void l3_matmul_tiled(const float* A, const float* b, float* C, int n) {
    __shared__ float sA[TILE_SIZE][TILE_SIZE];
    __shared__ float sB[TILE_SIZE][TILE_SIZE];

    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float tmp = 0.0f;

    for (int i = 0; i < n / TILE_SIZE; ++i) {
        // Load data ke shared memory secara kooperatif
        sA[threadIdx.y][threadIdx.x] = A[row * n + (i * TILE_SIZE + threadIdx.x)];
        sB[threadIdx.y][threadIdx.x] = b[(i * TILE_SIZE + threadIdx.y) * n + col];
        __syncthreads();

        // Hitung perkalian parsial dari ubin (tile)
        for (int k = 0; k < TILE_SIZE; ++k) {
            tmp += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < n && col < n) {
        C[row * n + col] = tmp;
    }
}

int main() {
    // Variasi dimensi matriks persegi (n x n)
    // Gunakan kelipatan TILE_SIZE (16) untuk penyederhanaan
    std::vector<int> sizes = {10, 100, 1000, 10000, 30000};
    printf("Matrix_Size,E2E_Time_ms\n");

    for (int n : sizes) {
        // Alokasi dan inisialisasi data di Host (CPU)
        size_t matrix_size = n * n * sizeof(float);
        std::vector<float> h_A(n * n, 1.1f);
        std::vector<float> h_B(n * n, 0.8f);
        std::vector<float> h_C(n * n, 0.0f);

        // Alokasi memori di Device (GPU)
        float *d_A, *d_B, *d_C;
        CHECK(cudaMalloc(&d_A, matrix_size));
        CHECK(cudaMalloc(&d_B, matrix_size));
        CHECK(cudaMalloc(&d_C, matrix_size));

        // Konfigurasi Grid dan Block 2D
        dim3 threads(TILE_SIZE, TILE_SIZE);
        dim3 grid((n + TILE_SIZE - 1) / TILE_SIZE, (n + TILE_SIZE - 1) / TILE_SIZE);

        // --- MULAI PENGUKURAN E2E ---
        auto start_e2e = std::chrono::high_resolution_clock::now();

        // Transfer input ke GPU
        CHECK(cudaMemcpy(d_A, h_A.data(), matrix_size, cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_B, h_B.data(), matrix_size, cudaMemcpyHostToDevice));

        // Eksekusi Kernel
        l3_matmul_tiled<<<grid, threads>>>(d_A, d_B, d_C, n);

        // Ambil hasil kembali ke CPU
        CHECK(cudaMemcpy(h_C.data(), d_C, matrix_size, cudaMemcpyDeviceToHost));
        CHECK(cudaDeviceSynchronize()); 

        auto end_e2e = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed = end_e2e - start_e2e;
        // --- SELESAI PENGUKURAN E2E ---

        printf("%dx%d,%.4f\n", n, n, elapsed.count());

        // Pembersihan
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    }

    return 0;
}