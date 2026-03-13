// Compile: nvcc -O3 -std=c++17 -arch=sm_75 bench_cuda_L3_kernels.cu -o bench_cuda_L3_kernels // Kompilasi

#include <cuda_runtime.h>                                                      // CUDA runtime
#include <cstdio>                                                              // printf
#include <cstdlib>                                                             // std::exit
#include <vector>                                                              // std::vector
#include <algorithm>                                                           // std::sort
#include <chrono>                                                              // std::chrono
#include <random>

#define CUDA_CHECK(x) do {                                                     /* Makro cek error CUDA */ \
  cudaError_t err = (x);                                                       /* Jalankan call */ \
  if (err != cudaSuccess) {                                                    /* Jika error */ \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); /* Print */ \
    std::exit(1);                                                              /* Exit */ \
  }                                                                            /* end if */ \
} while(0)                                                                     /* end do-while */

static void fill_mat(float* A, int n, uint32_t seed){                          // Isi matriks n×n
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  int nn = n * n;                                                               // untuk n<=30000
  for (int i = 0; i < nn; i++) {
    A[i] = dist(rng);
  }}

static double median(std::vector<double>& xs){                                 // Median helper
  std::sort(xs.begin(), xs.end());                                             // Sort
  int m=(int)xs.size();                                                        // Count
  if(m&1) return xs[m/2];                                                      // Odd
  return 0.5*(xs[m/2-1]+xs[m/2]);                                              // Even
}

static double event_ms(cudaEvent_t a, cudaEvent_t b){                          // CUDA event elapsed ms
  float ms=0.f;                                                                // Output
  CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));                                   // Compute elapsed
  return (double)ms;                                                           // Return
}

#ifndef TILE
#define TILE 16                                                                // Ukuran tile untuk shared memory
#endif

__global__ void l3_matmul_tiled(const float* A, const float* B, float* C, int n){ // Kernel L3: C = A·B
  __shared__ float As[TILE][TILE];                                             // Tile A di shared memory
  __shared__ float Bs[TILE][TILE];                                             // Tile B di shared memory

  int row = blockIdx.y * TILE + threadIdx.y;                                   // Row global C yang dihitung thread
  int col = blockIdx.x * TILE + threadIdx.x;                                   // Col global C yang dihitung thread

  float acc = 0.f;                                                             // Akumulator C[row,col]
  int tiles = (n + TILE - 1) / TILE;                                           // Banyak tile pada dimensi K

  for(int t=0;t<tiles;t++){                                                    // Loop tiap tile
    int a_col = t*TILE + threadIdx.x;                                          // Kolom A yang di-load
    int b_row = t*TILE + threadIdx.y;                                          // Baris B yang di-load

    As[threadIdx.y][threadIdx.x] = (row<n && a_col<n) ? A[(size_t)row*n + a_col] : 0.f; // Load A tile / padding
    Bs[threadIdx.y][threadIdx.x] = (b_row<n && col<n) ? B[(size_t)b_row*n + col] : 0.f; // Load B tile / padding
    __syncthreads();                                                           // Tunggu semua thread load tile

    #pragma unroll
    for(int k=0;k<TILE;k++) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];    // Multiply-accumulate untuk tile
    __syncthreads();                                                           // Sinkron sebelum tile berikutnya (reuse shared memory)
  }                                                                            // End tile loop

  if(row<n && col<n) C[(size_t)row*n + col] = acc;                             // Simpan hasil jika indeks valid
}

int main(){                                                                    // Main
  std::vector<int> sizes = {10,100,1000,10000,30000};                          // Ukuran n untuk L3
  printf("level,shape,cuda_kernel_ms,cuda_e2e_ms\n");                          // Header CSV

  for(int n: sizes){                                                           // Loop ukuran n
    std::vector<float> hA((size_t)n*n), hB((size_t)n*n), hC((size_t)n*n);      // Host matrices A,B,C
    fill_mat(hA.data(), n, 333u+n);                                            // Isi A
    fill_mat(hB.data(), n, 444u+n);                                            // Isi B

    float *dA=nullptr,*dB=nullptr,*dC=nullptr;                                 // Device A,B,C
    CUDA_CHECK(cudaMalloc(&dA, (size_t)n*n*sizeof(float)));                    // Alokasi VRAM A
    CUDA_CHECK(cudaMalloc(&dB, (size_t)n*n*sizeof(float)));                    // Alokasi VRAM B
    CUDA_CHECK(cudaMalloc(&dC, (size_t)n*n*sizeof(float)));                    // Alokasi VRAM C

    dim3 tblock(TILE, TILE);                                                   // 2D block: TILE×TILE threads
    dim3 grid((n + TILE - 1)/TILE, (n + TILE - 1)/TILE);                       // 2D grid menutup seluruh matriks C

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), (size_t)n*n*sizeof(float), cudaMemcpyHostToDevice)); // H2D A
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), (size_t)n*n*sizeof(float), cudaMemcpyHostToDevice)); // H2D B
    l3_matmul_tiled<<<grid, tblock>>>(dA, dB, dC, n);                          // Warmup GEMM
    CUDA_CHECK(cudaDeviceSynchronize());                                       // Sync

    int reps = (n <= 1024) ? 10 : 5;                                           // Repetisi kernel-only (lebih kecil untuk n besar)
    std::vector<double> ker, e2e;                                              // Timing arrays
    ker.reserve(reps);                                                         // Reserve
    e2e.reserve(std::max(2, reps/2));                                          // Reserve

    cudaEvent_t s,e;                                                           // CUDA events
    CUDA_CHECK(cudaEventCreate(&s));                                           // Create start event
    CUDA_CHECK(cudaEventCreate(&e));                                           // Create end event

    for(int r=0;r<reps;r++){                                                   // Kernel-only timing loop
      CUDA_CHECK(cudaEventRecord(s));                                          // Record start
      l3_matmul_tiled<<<grid, tblock>>>(dA, dB, dC, n);                        // Compute
      CUDA_CHECK(cudaEventRecord(e));                                          // Record end
      CUDA_CHECK(cudaEventSynchronize(e));                                     // Wait end
      ker.push_back(event_ms(s,e));                                            // Save kernel ms
    }                                                                          // End kernel loop

    int e2e_reps = std::max(2, reps/2);                                        // e2e reps
    for(int r=0;r<e2e_reps;r++){                                               // e2e loop
      CUDA_CHECK(cudaDeviceSynchronize());                                     // Ensure idle
      auto t0=std::chrono::high_resolution_clock::now();                       // Start CPU timer

      CUDA_CHECK(cudaMemcpy(dA, hA.data(), (size_t)n*n*sizeof(float), cudaMemcpyHostToDevice)); // H2D A
      CUDA_CHECK(cudaMemcpy(dB, hB.data(), (size_t)n*n*sizeof(float), cudaMemcpyHostToDevice)); // H2D B
      l3_matmul_tiled<<<grid, tblock>>>(dA, dB, dC, n);                        // Compute
      CUDA_CHECK(cudaMemcpy(hC.data(), dC, (size_t)n*n*sizeof(float), cudaMemcpyDeviceToHost)); // D2H C
      CUDA_CHECK(cudaDeviceSynchronize());                                     // Sync

      auto t1=std::chrono::high_resolution_clock::now();                       // Stop timer
      e2e.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());  // Save e2e ms
    }                                                                          // End e2e loop

    printf("L3,A(%dx%d)·B(%dx%d),%.6f,%.6f\n", n,n,n,n, median(ker), median(e2e)); // Print CSV line

    CUDA_CHECK(cudaEventDestroy(s));                                           // Destroy start event
    CUDA_CHECK(cudaEventDestroy(e));                                           // Destroy end event
    CUDA_CHECK(cudaFree(dA));                                                  // Free A
    CUDA_CHECK(cudaFree(dB));                                                  // Free B
    CUDA_CHECK(cudaFree(dC));                                                  // Free C
  }                                                                            // End sizes loop

  return 0;                                                                    // Done
}