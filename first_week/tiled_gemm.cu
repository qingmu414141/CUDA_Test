#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <algorithm>

// ==========================================
// 核心参数配置
// ==========================================
// TILE_WIDTH 定义了分块的大小。
// 通常设置为 16 或 32。32x32 = 1024 线程，刚好是目前 GPU Block 的上限。
#define TILE_WIDTH 32

// ==========================================
// Kernel: 分块矩阵乘法 (Tiled SGEMM)
// ==========================================
__global__ void sgemm_tiled(const float *A, const float *B, float *C, int M, int N, int K) {
    // 1. 声明 Shared Memory
    // 用来存放 A 和 B 的一个分块 (Tile)
    // 技巧：为了防止 Bank Conflict (虽然在 float32 这种访问模式下，
    // 标准 [32][32] 此时通常利用广播机制或无冲突访问，但在某些特定 stride 下，
    // 写成 [TILE_WIDTH][TILE_WIDTH + 1] 进行 Padding 是通用消除冲突的技巧)
    __shared__ float s_A[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_B[TILE_WIDTH][TILE_WIDTH];

    // 2. 计算索引
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // 目标矩阵 C 中的行和列索引
    int row = blockIdx.y * TILE_WIDTH + ty;
    int col = blockIdx.x * TILE_WIDTH + tx;

    float val = 0.0f;

    // 3. 循环遍历所有的 Tile (从左到右滑窗)
    // m 是 Tile 的索引，总共有 ceil(K / TILE_WIDTH) 个 Tile
    for (int m = 0; m < (K + TILE_WIDTH - 1) / TILE_WIDTH; ++m) {
        // --- 阶段 A: 协作加载数据到 Shared Memory ---

        // 加载 A 的 Tile 元素：s_A[ty][tx]
        // A 的全局索引：行 = row, 列 = m * TILE_WIDTH + tx
        int a_col = m * TILE_WIDTH + tx;
        if (row < M && a_col < K) {
            s_A[ty][tx] = A[row * K + a_col];
        } else {
            s_A[ty][tx] = 0.0f; // 边界外补 0
        }

        // 加载 B 的 Tile 元素：s_B[ty][tx]
        // 注意：这里我们让线程加载 B 中对应位置的数据
        // B 的全局索引：行 = m * TILE_WIDTH + ty, 列 = col
        int b_row = m * TILE_WIDTH + ty;
        if (b_row < K && col < N) {
            s_B[ty][tx] = B[b_row * N + col];
        } else {
            s_B[ty][tx] = 0.0f; // 边界外补 0
        }

        // --- 阶段 B: 同步 ---
        // 必须等待 Block 内所有线程都加载完数据，才能开始计算
        __syncthreads();

        // --- 阶段 C: 计算 Partial Dot Product ---
        // 在当前 Tile 内进行矩阵乘法
        #pragma unroll
        for (int k =0; k < TILE_WIDTH; ++k) {
            // A 的行不动，扫列; B 的列不动，扫行
            val += s_A[ty][k] * s_B[k][tx];
        }

        // --- 阶段 D: 再次同步 ---
        // 必须等待所有线程计算完，才能进入下一轮循环覆盖 Shared Memory
        __syncthreads();
    }

    // 4. 写回结果
    if (row < M && col < N) {
        C[row * N + col] = val;
    }
}

// ==========================================
// 辅助代码：Host 端测试与验证
// ==========================================
void checkResult(const float* hostRef, const float* gpuRef, int N) {
    double epsilon = 1.0E-4;
    for (int i = 0; i < N; i++) {
        if (abs(hostRef[i] - gpuRef[i]) > epsilon) {
            printf("Mismatch at %d: Host %f, GPU %f\n", i, hostRef[i], gpuRef[i]);
            return;
        }
    }
    printf("Check Passed!\n");
}

int main() {
    // 矩阵大小 (尽量大一点以体现性能优势)
    int M = 1024;
    int N = 1024;
    int K = 1024;
    size_t bytes_A = M * K * sizeof(float);
    size_t bytes_B = K * N * sizeof(float);
    size_t bytes_C = M * N * sizeof(float);

    // Host 内存分配
    std::vector<float> h_A(M * K);
    std::vector<float> h_B(K * N);
    std::vector<float> h_C(M * N);
    std::vector<float> h_C_ref(M * N);  // 用于 CPU 验证

    // 初始化
    for (int i = 0; i < M * K; i++) h_A[i] = rand() / (float)RAND_MAX;
    for (int i = 0; i < K * N; i++) h_B[i] = rand() / (float)RAND_MAX;

    // Device 内存分配
    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, bytes_A);
    cudaMalloc(&d_B, bytes_B);
    cudaMalloc(&d_C, bytes_C);

    // 数据拷贝 H -> D
    cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice);

    // 启动 Kernel
    dim3 blockDim(TILE_WIDTH, TILE_WIDTH);
    dim3 gridDim((N + TILE_WIDTH -1) / TILE_WIDTH, (M + TILE_WIDTH -1) / TILE_WIDTH);

    printf("Kernel Launch Configuration: Grid=(%d, %d), Block=(%d, %d)\n", 
           gridDim.x, gridDim.y, blockDim.x, blockDim.y);
    
    // 计时
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    sgemm_tiled<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop);
    
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("Time elapsed: %f ms\n", milliseconds);
    printf("Performance: %f GFLOPS\n", (2.0f * M * N * K) / (milliseconds * 1e6));

    // 拷贝回 Host
    cudaMemcpy(h_C.data(), d_C, bytes_C, cudaMemcpyDeviceToHost);

    // 简单的 CPU 验证 (只验证左上角一个小块，全量验证太慢)
    // 实际项目中应使用 OpenBLAS 或 MKL 对比
    printf("Verifying result (CPU single thread, may take a moment)...\n");
    for(int i=0; i<M; ++i) {
        for(int j=0; j<N; ++j) {
            float sum = 0;
            for(int k=0; k<K; ++k) sum += h_A[i*K+k] * h_B[k*N+j];
            h_C_ref[i*N+j] = sum;
        }
    }
    checkResult(h_C_ref.data(), h_C.data(), M*N);

    // 清理
    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}