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

// Kernel L2: Perkalian Matriks-Vektor (y = A * x)
__global__ void l2_matvec_kernel(const float* A, const float* x, float* out, int n) {
    // Menghitung indeks baris global untuk setiap thread
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Pastikan thread tidak mengakses indeks di luar ukuran matriks n
    if (row < n) {
        float val = 0.0f;
        for (int col = 0; col < n; ++col) {
            // A[row * n + col] mengakses elemen matriks baris 'row' kolom 'col'
            val += A[row * n + col] * x[col];
        }
        out[row] = val; // Menyimpan hasil ke vektor output out
    }
}

int main() {
    // Variasi dimensi matriks persegi (n x n) untuk diuji
    std::vector<int> sizes = {10, 100, 1000, 10000, 30000};
    printf("Matrix_Size,E2E_Time_ms\n");

    for (int n : sizes) {
        // Alokasi dan inisialisasi data di Host (CPU)
        std::vector<float> h_A(n * n, 1.0f); // Matriks A, direpresentasikan dalam vektor ukurain n x n
        std::vector<float> h_x(n, 2.0f);     // Vektor x
        std::vector<float> h_out(n, 0.0f);   // Vektor hasil out

        // Alokasi memori di Device (GPU)
        float *d_A, *d_x, *d_out;
        CHECK(cudaMalloc(&d_A, n * n * sizeof(float)));
        CHECK(cudaMalloc(&d_x, n * sizeof(float)));
        CHECK(cudaMalloc(&d_out, n * sizeof(float)));

        // Konfigurasi Grid: 1 thread per baris matriks
        int threadsPerBlock = 256;
        int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

        // --- MULAI PENGUKURAN E2E ---
        // Mencakup H2D transfer, eksekusi kernel, dan D2H transfer
        auto start_e2e = std::chrono::high_resolution_clock::now();

        CHECK(cudaMemcpy(d_A, h_A.data(), n * n * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_x, h_x.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        l2_matvec_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_x, d_out, n);

        CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaDeviceSynchronize()); // Pastikan GPU selesai sebelum stop timer

        auto end_e2e = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed = end_e2e - start_e2e;
        // --- SELESAI PENGUKURAN E2E ---

        printf("%dx%d,%.4f\n", n, n, elapsed.count());

        // hapus variabel yang sudah tidak digunakan GPU
        cudaFree(d_A); cudaFree(d_x); cudaFree(d_out);
    }

    return 0;
}