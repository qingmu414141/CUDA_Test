#include <stdio.h>
#include <cuda_runtime.h>

#define N 4096
#define TILE_WIDTH 16   // 必须等于 Block 的宽/高

// --- GPU 核函数 (使用 Shared Memory 优化) ---
__global__ void matrix_mul_shared(float *d_a, float *d_b, float *d_c, int n) {
    // 1. 定义 Shared Memory
    // __shared__ 声明变量存在于片上共享内存中，同一个 Block 内的所有线程可见
    __shared__ float s_a[TILE_WIDTH][TILE_WIDTH];
    __shared__ float s_b[TILE_WIDTH][TILE_WIDTH];

    // 2. 计算全局索引 (你在大矩阵中的位置)
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // 3. 计算局部索引 (你在当前 Tile 中的位置)
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    float val = 0.0f;

    // 4. 循环处理每一个 Tile
    // 比如 n=1024, TILE=16, 那么我们需要处理 1024/16 = 64 个 Tile
    for (int m = 0; m < n / TILE_WIDTH; ++m) {
        // --- 阶段 A: 联合搬运数据 ---
        // 每个线程负责搬运一个元素从 Global -> Shared
        
        // 加载 A 的元素：行不变，列随着 Tile 移动
        // A[row][m * TILE_WIDTH + tx]
        s_a[ty][tx] = d_a[row * n + (m * TILE_WIDTH + tx)];

        // 加载 B 的元素：行随着 Tile 移动，列不变
        // B[m * TILE_WIDTH + ty][col]
        s_b[ty][tx] = d_b[(m * TILE_WIDTH + ty) * n + col];

        // ⚠️ 关键同步：必须等待 Block 内所有线程都把数据搬完了，才能进行下一步计算
        __syncthreads();

        // --- 阶段 B: 在 Shared Memory 上计算 ---
        for (int k =0; k < TILE_WIDTH; ++k) {
            val += s_a[ty][k] * s_b[k][tx];
        }

        // ⚠️ 关键同步：必须等待所有线程都算完了当前 Tile，才能进入下一次循环去覆盖 Shared Memory
        __syncthreads();
    }

    // 5. 写回结果
    d_c[row * n + col] = val;
}

int main() {
    // 1. 计算整个矩阵的字节大小 (N * N 个 float)
    size_t matrix_bytes = N * N * sizeof(float);

    // 计时变量
    cudaEvent_t start, stop;
    float elapsedTime, totalTime;
    
    // 创建CUDA事件用于计时
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 记录开始时间（总时间）
    cudaEventRecord(start, 0);

    // --- 1. Host (CPU) 内存分配与初始化 ---
    float *h_a = (float *)malloc(matrix_bytes);
    float *h_b = (float *)malloc(matrix_bytes);
    float *h_c = (float *)malloc(matrix_bytes);
    
    // 初始化数据 (扁平化索引)
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            h_a[i * N + j] = 1.0f;
            h_b[i * N + j] = 2.0f;
        } 
    }

    // --- 2. Device (GPU) 显存分配 ---
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, matrix_bytes);
    cudaMalloc(&d_b, matrix_bytes);
    cudaMalloc(&d_c, matrix_bytes);

    // --- 3. 将数据从 Host 拷贝到 Device ---
    // 参数顺序：目标，源，大小，方向
    cudaMemcpy(d_a, h_a, matrix_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, matrix_bytes, cudaMemcpyHostToDevice);

    // --- 4. 启动 Kernel (配置执行参数) ---
    dim3 blockSize(TILE_WIDTH, TILE_WIDTH);         // 一个 Block 有 16x16 = 256 个线程
    dim3 gridSize = (N / TILE_WIDTH, N / TILE_WIDTH);
    
    printf("Kernel Launch: Grid(%d, %d), Block(%d, %d)\n", 
           gridSize.x, gridSize.y, blockSize.x, blockSize.y);

    // 记录GPU执行开始时间
    cudaEventRecord(start, 0);
    
    // 启动！
    matrix_mul_shared <<<gridSize, blockSize>>>(d_a, d_b, d_c, N);
    
    // 记录GPU执行结束时间
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    
    // 计算GPU执行时间
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("GPU kernel execution time: %.3f ms\n", elapsedTime);

    // --- 5. 将结果从 Device 拷回 Host ---
    // 这一步会自动等待 GPU 计算完成（隐式同步）
    cudaMemcpy(h_c, d_c, matrix_bytes, cudaMemcpyDeviceToHost);

    // 简单验证 (C[0][0] 应该是 1.0 * 2.0 * N = 2048)
    printf("Verify: C[0][0] = %f (Expected: %f)\n", h_c[0], 2.0f * N);

    // --- 7. 释放内存 ---
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    free(h_a);
    free(h_b);
    free(h_c);
    
    // 计算总执行时间
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&totalTime, start, stop);
    printf("Total execution time: %.3f ms\n", totalTime);
    
    // 销毁事件
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}