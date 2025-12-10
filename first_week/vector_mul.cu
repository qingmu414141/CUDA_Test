#include <stdio.h>
#include <cuda_runtime.h>

// 宏定义：数组维度 N
#define N 4096

// --- GPU 核函数 ---
// 这里的代码是在 GPU 上并行的，每个线程处理一个元素
__global__ void vector_mul_kernel(float *d_a, float *d_b, float *d_c, int n) {
    // 1. 计算当前线程对应的行和列
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    // 2. 边界检查（防止 Grid 尺寸超过矩阵大小时越界）
    if (row < n && col < n) {
        float sum = 0.0f;
        // 3. 计算点积：A 的第 row 行 与 B 的第 col 列
        for (int k = 0; k < n; k++) {
            // ⚠️ 关键修正：将二维坐标映射到一维内存
            // A[row][k] -> d_a[row * n + k]
            // B[k][col] -> d_b[k * n + col]
            sum += d_a[row * n + k] * d_b[k * n + col];
        }
        // 写入结果
        d_c[row * n + col] = sum;
    }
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
    dim3 blockSize(16, 16);         // 一个 Block 有 16x16 = 256 个线程
    dim3 gridSize = ((N + blockSize.x - 1) / blockSize.x,
                        (N + blockSize.y - 1) / blockSize.y);
    
    printf("Kernel Launch: Grid(%d, %d), Block(%d, %d)\n", 
           gridSize.x, gridSize.y, blockSize.x, blockSize.y);

    // 记录GPU执行开始时间
    cudaEventRecord(start, 0);
    
    // 启动！
    vector_mul_kernel <<<gridSize, blockSize>>>(d_a, d_b, d_c, N);
    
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