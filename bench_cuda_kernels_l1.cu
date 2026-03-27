#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>

// Makro untuk validasi setiap fungsi CUDA agar program berhenti jika ada error
#define CHECK(call) { \
    const cudaError_t error = call; \
    if (error != cudaSuccess) { \
        printf("Error: %s:%d, reason: %s\n", __FILE__, __LINE__, cudaGetErrorString(error)); \
        exit(1); \
    } \
}

// Kernel L1 Dot Product: menghitung perkalian elemen-per-elemen dan menjumlahkannya
__global__ void l1_dot_kernel(const float* a, const float* b, float* out, int n) {
    extern __shared__ float smem[]; 
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid; // Menghitung indeks global menggunakan variabel built-in
    int stride = blockDim.x * gridDim.x;  // Menghitung banyaknya thread yang bekerja

    float acc = 0.0f;
    for (int i = idx; i < n; i += stride) {
        acc += a[i] * b[i];
    }

    smem[tid] = acc; // store hasil dari masing-masing perkalian sesuai index ke variabel shared memory
    __syncthreads(); // tunggu hingga proses di threads lain selesai

    // Reduksi paralel untuk menjumlahkan hasil di dalam satu blok
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }

    if (tid == 0) atomicAdd(out, smem[0]); // Menambahkan hasil akhir blok ke memori global
}

int main() {
    // Berbagai ukuran vektor untuk dibandingkan
    std::vector<int> sizes = {10, 100, 1000, 10000, 30000};
    printf("Vector_Size,E2E_Time_ms\n");

    for (int n : sizes) {
        // Persiapan data di Host (CPU)
        std::vector<float> h_a(n, 1.0f), h_b(n, 2.0f);  // inisiasi vektor a dan b yang ada di host dengan panjang/dimensi n berisi nilai 1.0 dan 2.0
        float h_out = 0;  // inisiasi variabel untuk nilai hasil di host

        float *d_a, *d_b, *d_out;   // inisiasi vektor a dan b yang ada di device/gpu
        CHECK(cudaMalloc(&d_a, n * sizeof(float))); // alokasi variabel a dengan ukuran n di gpu
        CHECK(cudaMalloc(&d_b, n * sizeof(float))); // alokasi variabel b dengan ukuran n di gpu
        CHECK(cudaMalloc(&d_out, sizeof(float))); // alokasi variabel out di device/gpu

        // Konfigurasi Grid dan Block
        int threadsPerBlock = 256;
        int blocksPerGrid = std::min(1024, (n + threadsPerBlock - 1) / threadsPerBlock);  // dinamis, minimum antara 1024 dan 1 + (n-1)/threadperblock (blockdim.x)
        size_t sharedMemSize = threadsPerBlock * sizeof(float); // mem size jumlah thhread per blok x ukuran float (4 byte / 32 bit)
        // --- MULAI PENGUKURAN E2E ---
        // Mencakup transfer data H2D, eksekusi kernel, dan transfer D2H
        auto start_e2e = std::chrono::high_resolution_clock::now();

        // host to device
        CHECK(cudaMemcpy(d_a, h_a.data(), n * sizeof(float), cudaMemcpyHostToDevice)); // copy variabel a dari host ke device
        CHECK(cudaMemcpy(d_b, h_b.data(), n * sizeof(float), cudaMemcpyHostToDevice)); // copy variabel b dari host ke device
        CHECK(cudaMemset(d_out, 0, sizeof(float))); // set nilai variabel out di device

        l1_dot_kernel<<<blocksPerGrid, threadsPerBlock, sharedMemSize>>>(d_a, d_b, d_out, n);
        
        // device to host
        CHECK(cudaMemcpy(&h_out, d_out, sizeof(float), cudaMemcpyDeviceToHost)); // copy variabel out dari device ke host
        CHECK(cudaDeviceSynchronize()); // Memastikan GPU selesai sebelum menghentikan timer

        auto end_e2e = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double, std::milli> elapsed = end_e2e - start_e2e;
        // --- SELESAI PENGUKURAN E2E ---

        printf("%d,%.4f\n", n, elapsed.count());

        // hapus variabel yang sudah tidak digunakan GPU
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_out);
    }

    return 0;
}