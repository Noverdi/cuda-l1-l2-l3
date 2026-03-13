// Compile: nvcc -O3 -std=c++17 -arch=sm_75 bench_cuda_L1_kernels.cu -o bench_cuda_L1_kernels // Perintah kompilasi

#include <cuda_runtime.h>                                                      // Header CUDA runtime API (cudaMalloc, cudaMemcpy, cudaEvent, dll.)
#include <cstdio>                                                              // Header I/O C (printf, fprintf)
#include <cstdlib>                                                             // Header util C (exit/std::exit)
#include <vector>                                                              // std::vector untuk buffer host dan list timing
#include <algorithm>                                                           // std::sort untuk median
#include <chrono>                                                              // std::chrono untuk timing end-to-end di CPU
#include <random>

#define CUDA_CHECK(x) do {                                                     /* Makro: wrap call CUDA sekaligus cek error */ \
  cudaError_t err = (x);                                                       /* Jalankan call CUDA dan simpan statusnya */ \
  if (err != cudaSuccess) {                                                    /* Jika gagal */ \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); /* Print file:line + pesan error */ \
    std::exit(1);                                                              /* Keluar program dengan error */ \
  }                                                                            /* end if */ \
} while(0)                                                                     /* do-while supaya makro bertingkah seperti 1 statement */

static void fill_vec(float* x, int n, uint32_t seed){                          // Isi vektor host x panjang n dengan angka random [0,1]
  std::mt19937 rng(seed);                                                      // engine (Mersenne Twister 32-bit)
  std::uniform_real_distribution<float> dist(0.0f, 1.0f);                      // distribusi uniform

  for (int i = 0; i < n; i++) {
    x[i] = dist(rng);                                                           // generate float random
  }
}

static double median(std::vector<double>& xs){                                 // Hitung median dari vector waktu (ms)
  std::sort(xs.begin(), xs.end());                                             // Urutkan data agar median mudah diambil
  int m = (int)xs.size();                                                      // Jumlah elemen
  if (m & 1) return xs[m/2];                                                   // Jika ganjil, ambil elemen tengah
  return 0.5 * (xs[m/2 - 1] + xs[m/2]);                                        // Jika genap, rata-rata dua elemen tengah
}

static double event_ms(cudaEvent_t a, cudaEvent_t b){                          // Helper: durasi antara dua CUDA event dalam ms
  float ms = 0.0f;                                                             // variabel durasi (float)
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));                                 // Hitung selisih event di GPU timeline
  return (double)ms;                                                           // Kembalikan sebagai double
}

__global__ void l1_dot_kernel(const float* a, const float* b, float* out, int n){ // Kernel L1 dot: out = sum_i a[i]*b[i]
  extern __shared__ float smem[];                                              // Shared memory dinamis untuk reduksi per-block
  int tid = threadIdx.x;                                                       // ID thread dalam block
  int idx = blockIdx.x * blockDim.x + tid;                                     // Indeks global awal yang ditangani thread
  int stride = blockDim.x * gridDim.x;                                         // Stride untuk grid-stride loop (menutup n besar)

  float acc = 0.0f;                                                            // Akumulator lokal thread
  for (int i = idx; i < n; i += stride) {                                      // Setiap thread memproses beberapa elemen dengan stride
    acc += a[i] * b[i];                                                        // Tambahkan hasil perkalian ke akumulator
  }                                                                            // End loop grid-stride

  smem[tid] = acc;                                                             // Simpan akumulator thread ke shared memory
  __syncthreads();                                                             // Sinkronisasi agar semua smem terisi

  for (int s = blockDim.x/2; s > 0; s >>= 1) {                                 // Reduksi paralel: bagi dua tiap tahap
    if (tid < s) smem[tid] += smem[tid + s];                                   // Jumlahkan pasangan elemen
    __syncthreads();                                                           // Sinkronisasi sebelum tahap berikutnya
  }                                                                            // End reduction loop

  if (tid == 0) atomicAdd(out, smem[0]);                                       // Thread 0 tiap block menambahkan hasil block ke out (atomic)
}

int main(){                                                                    // Entry point program
  std::vector<int> sizes = {10, 100, 1000, 10000, 30000};                      // Daftar ukuran vektor yang dibenchmark (maks 30k)
  printf("level,shape,cuda_kernel_ms,cuda_e2e_ms\n");                          // Header CSV output

  for (int n : sizes) {                                                        // Loop setiap ukuran n
    std::vector<float> ha(n), hb(n);                                           // Buffer host untuk vektor a dan b
    fill_vec(ha.data(), n, 123u + n);                                          // Isi a host dengan random
    fill_vec(hb.data(), n, 456u + n);                                          // Isi b host dengan random

    float *da = nullptr, *db = nullptr, *dout = nullptr;                       // Pointer device (VRAM) untuk a,b,output
    CUDA_CHECK(cudaMalloc(&da, (size_t)n * sizeof(float)));                    // Alokasi VRAM untuk a
    CUDA_CHECK(cudaMalloc(&db, (size_t)n * sizeof(float)));                    // Alokasi VRAM untuk b
    CUDA_CHECK(cudaMalloc(&dout, sizeof(float)));                              // Alokasi VRAM untuk output scalar

    int threads = 256;                                                         // Threads per block
    int blocks  = std::min(1024, (n + threads - 1) / threads);                 // Banyak block (dibatasi 1024)
    size_t shmem = (size_t)threads * sizeof(float);                            // Shared memory per block untuk reduksi

    CUDA_CHECK(cudaMemcpy(da, ha.data(), (size_t)n*sizeof(float), cudaMemcpyHostToDevice)); // Copy a: H2D
    CUDA_CHECK(cudaMemcpy(db, hb.data(), (size_t)n*sizeof(float), cudaMemcpyHostToDevice)); // Copy b: H2D
    CUDA_CHECK(cudaMemset(dout, 0, sizeof(float)));                            // Set output = 0
    l1_dot_kernel<<<blocks, threads, shmem>>>(da, db, dout, n);                // Launch kernel warmup
    CUDA_CHECK(cudaDeviceSynchronize());                                       // Tunggu kernel selesai (sinkron)

    int reps = (n <= 10000) ? 30 : 15;                                         // Jumlah repetisi kernel timing
    std::vector<double> ker;                                                   // Simpan sampel kernel time (ms)
    std::vector<double> e2e;                                                   // Simpan sampel end-to-end time (ms)
    ker.reserve(reps);                                                         // Reserve agar tidak sering realloc
    e2e.reserve(std::max(5, reps/4));                                          // Reserve untuk e2e

    cudaEvent_t s, e;                                                          // CUDA events untuk timing kernel
    CUDA_CHECK(cudaEventCreate(&s));                                           // Buat event start
    CUDA_CHECK(cudaEventCreate(&e));                                           // Buat event end

    for (int r = 0; r < reps; r++) {                                           // Loop untuk mengukur kernel-only
      CUDA_CHECK(cudaMemset(dout, 0, sizeof(float)));                          // Reset output tiap run
      CUDA_CHECK(cudaEventRecord(s));                                          // Rekam event start
      l1_dot_kernel<<<blocks, threads, shmem>>>(da, db, dout, n);              // Launch kernel
      CUDA_CHECK(cudaEventRecord(e));                                          // Rekam event end
      CUDA_CHECK(cudaEventSynchronize(e));                                     // Tunggu sampai kernel selesai
      ker.push_back(event_ms(s, e));                                           // Simpan durasi kernel (ms)
    }                                                                          // End kernel timing loop

    int e2e_reps = std::max(5, reps/4);                                        // Repetisi e2e (lebih sedikit)
    for (int r = 0; r < e2e_reps; r++) {                                       // Loop end-to-end timing
      float out = 0.0f;                                                        // Buffer host untuk output
      CUDA_CHECK(cudaDeviceSynchronize());                                     // Pastikan GPU idle sebelum mulai timer
      auto t0 = std::chrono::high_resolution_clock::now();                     // Start timer CPU

      CUDA_CHECK(cudaMemcpy(da, ha.data(), (size_t)n*sizeof(float), cudaMemcpyHostToDevice)); // H2D a
      CUDA_CHECK(cudaMemcpy(db, hb.data(), (size_t)n*sizeof(float), cudaMemcpyHostToDevice)); // H2D b
      CUDA_CHECK(cudaMemset(dout, 0, sizeof(float)));                          // Reset output
      l1_dot_kernel<<<blocks, threads, shmem>>>(da, db, dout, n);              // Compute
      CUDA_CHECK(cudaMemcpy(&out, dout, sizeof(float), cudaMemcpyDeviceToHost)); // D2H output
      CUDA_CHECK(cudaDeviceSynchronize());                                     // Pastikan semua selesai

      auto t1 = std::chrono::high_resolution_clock::now();                     // Stop timer CPU
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();  // Konversi durasi ke ms
      e2e.push_back(ms);                                                       // Simpan durasi e2e
      (void)out;                                                               // Hindari warning “unused variable”
    }                                                                          // End e2e timing loop

    printf("L1,v(%d)·v(%d),%.6f,%.6f\n", n, n, median(ker), median(e2e));      // Cetak median kernel & e2e dalam format CSV

    CUDA_CHECK(cudaEventDestroy(s));                                           // Hapus event start
    CUDA_CHECK(cudaEventDestroy(e));                                           // Hapus event end
    CUDA_CHECK(cudaFree(da));                                                  // Free VRAM a
    CUDA_CHECK(cudaFree(db));                                                  // Free VRAM b
    CUDA_CHECK(cudaFree(dout));                                                // Free VRAM output
  }                                                                            // End loop sizes

  return 0;                                                                    // Selesai
}