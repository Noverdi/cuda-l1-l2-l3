// Compile: nvcc -O3 -std=c++17 -arch=sm_75 bench_cuda_L2_kernels.cu -o bench_cuda_L2_kernels // Kompilasi

#include <cuda_runtime.h>                                                      // CUDA runtime API
#include <cstdio>                                                              // printf
#include <cstdlib>                                                             // std::exit
#include <vector>                                                              // std::vector
#include <algorithm>                                                           // std::sort
#include <chrono>                                                              // std::chrono
#include <random>

#define CUDA_CHECK(x) do {                                                     /* Makro cek error CUDA */ \
  cudaError_t err = (x);                                                       /* Jalankan call CUDA */ \
  if (err != cudaSuccess) {                                                    /* Jika error */ \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); /* Print error */ \
    std::exit(1);                                                              /* Keluar */ \
  }                                                                            /* end if */ \
} while(0)                                                                     /* end do-while */

static void fill_vec(float* x, int n, uint32_t seed){                          // Isi vektor host x panjang n dengan angka random [0,1]
  std::mt19937 rng(seed);                                                      // engine (Mersenne Twister 32-bit)
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);                      // distribusi uniform

  for (int i = 0; i < n; i++) {
    x[i] = dist(rng);                                                           // generate float random
  }
}

static void fill_mat(float* A, int n, uint32_t seed){                          // Isi matriks n×n (row-major, 1D)
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);

  int nn = n * n;                                                               // untuk n<=30000
  for (int i = 0; i < nn; i++) {
    A[i] = dist(rng);
  }
}

static double median(std::vector<double>& xs){                                 // Median timing
  std::sort(xs.begin(), xs.end());                                             // Sort
  int m=(int)xs.size();                                                        // Count
  if(m&1) return xs[m/2];                                                      // Median ganjil
  return 0.5*(xs[m/2-1]+xs[m/2]);                                              // Median genap
}

static double event_ms(cudaEvent_t a, cudaEvent_t b){                          // Durasi event CUDA
  float ms=0.f;                                                                // Output float
  CUDA_CHECK(cudaEventElapsedTime(&ms,a,b));                                   // Hitung elapsed time
  return (double)ms;                                                           // Return double
}

__global__ void l2_matvec_kernel(const float* A, const float* x, float* y, int n){ // Kernel L2: y = A·x
  int row = blockIdx.x * blockDim.x + threadIdx.x;                             // Satu thread untuk satu baris output
  if(row<n){                                                                   // Jika row valid
    const float* Ar = A + (size_t)row * n;                                     // Pointer ke awal baris row
    float s=0.f;                                                               // Akumulator dot(row, x)
    for(int k=0;k<n;k++) s += Ar[k]*x[k];                                      // s += A[row,k]*x[k]
    y[row]=s;                                                                  // Simpan hasil y[row]
  }                                                                            // End if
}

int main(){                                                                    // Main
  std::vector<int> sizes = {10,100,1000,10000,30000};                          // Ukuran n untuk A(n×n) dan x(n)
  printf("level,shape,cuda_kernel_ms,cuda_e2e_ms\n");                          // Header CSV

  for(int n: sizes){                                                           // Loop tiap n
    std::vector<float> hA((size_t)n*n), hx(n), hy(n);                          // Host A, x, y
    fill_mat(hA.data(), n, 111u+n);                                            // Isi A
    fill_vec(hx.data(), n, 222u+n);                                            // Isi x

    float *dA=nullptr,*dx=nullptr,*dy=nullptr;                                 // Device A, x, y
    CUDA_CHECK(cudaMalloc(&dA, (size_t)n*n*sizeof(float)));                    // Alokasi VRAM A
    CUDA_CHECK(cudaMalloc(&dx, (size_t)n*sizeof(float)));                      // Alokasi VRAM x
    CUDA_CHECK(cudaMalloc(&dy, (size_t)n*sizeof(float)));                      // Alokasi VRAM y

    int threads=256;                                                           // Threads per block
    int blocks=(n+threads-1)/threads;                                          // Blocks untuk n baris

    CUDA_CHECK(cudaMemcpy(dA, hA.data(), (size_t)n*n*sizeof(float), cudaMemcpyHostToDevice)); // H2D A
    CUDA_CHECK(cudaMemcpy(dx, hx.data(), (size_t)n*sizeof(float), cudaMemcpyHostToDevice));   // H2D x
    l2_matvec_kernel<<<blocks,threads>>>(dA,dx,dy,n);                          // Warmup kernel
    CUDA_CHECK(cudaDeviceSynchronize());                                       // Sync

    int reps = (n<=1000)?20:10;                                                // Repetisi timing
    std::vector<double> ker, e2e;                                              // Buffer timing
    ker.reserve(reps);                                                         // Reserve
    e2e.reserve(std::max(3, reps/3));                                          // Reserve

    cudaEvent_t s,e;                                                           // CUDA events
    CUDA_CHECK(cudaEventCreate(&s));                                           // Create start
    CUDA_CHECK(cudaEventCreate(&e));                                           // Create end

    for(int r=0;r<reps;r++){                                                   // Kernel-only loop
      CUDA_CHECK(cudaEventRecord(s));                                          // Record start
      l2_matvec_kernel<<<blocks,threads>>>(dA,dx,dy,n);                        // Compute
      CUDA_CHECK(cudaEventRecord(e));                                          // Record end
      CUDA_CHECK(cudaEventSynchronize(e));                                     // Wait end
      ker.push_back(event_ms(s,e));                                            // Save kernel ms
    }                                                                          // End kernel timing

    int e2e_reps = std::max(3, reps/3);                                        // e2e reps
    for(int r=0;r<e2e_reps;r++){                                               // e2e loop
      CUDA_CHECK(cudaDeviceSynchronize());                                     // Ensure idle
      auto t0=std::chrono::high_resolution_clock::now();                       // Start CPU timer

      CUDA_CHECK(cudaMemcpy(dA, hA.data(), (size_t)n*n*sizeof(float), cudaMemcpyHostToDevice)); // H2D A
      CUDA_CHECK(cudaMemcpy(dx, hx.data(), (size_t)n*sizeof(float), cudaMemcpyHostToDevice));   // H2D x
      l2_matvec_kernel<<<blocks,threads>>>(dA,dx,dy,n);                        // Compute
      CUDA_CHECK(cudaMemcpy(hy.data(), dy, (size_t)n*sizeof(float), cudaMemcpyDeviceToHost));   // D2H y
      CUDA_CHECK(cudaDeviceSynchronize());                                     // Sync

      auto t1=std::chrono::high_resolution_clock::now();                       // Stop timer
      e2e.push_back(std::chrono::duration<double,std::milli>(t1-t0).count());  // Save ms
    }                                                                          // End e2e loop

    printf("L2,A(%dx%d)·x(%d),%.6f,%.6f\n", n,n,n, median(ker), median(e2e));  // Print CSV line

    CUDA_CHECK(cudaEventDestroy(s));                                           // Destroy start event
    CUDA_CHECK(cudaEventDestroy(e));                                           // Destroy end event
    CUDA_CHECK(cudaFree(dA));                                                  // Free A
    CUDA_CHECK(cudaFree(dx));                                                  // Free x
    CUDA_CHECK(cudaFree(dy));                                                  // Free y
  }                                                                            // End sizes loop
  return 0;                                                                    // Done
}