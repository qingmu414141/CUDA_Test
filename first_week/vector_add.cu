#include <stdio.h>
#include <cuda_runtime.h>

// 宏定义：数组长度 N
#define N 10000000 // 1000万个元素

// --- GPU 核函数 ---
// 这里的代码是在 GPU 上并行的，每个线程处理一个元素
__global__ void vector_add(float *d_a, float *d_b, float *d_c, int n) {
    // 1. 计算当前线程的全局唯一索引 ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // 2. 算出整个 Grid 一共有多少个线程 (跨步步长)
    int stride = blockDim.x * gridDim.x;

    // 3. 循环处理
    // 线程像收割机一样，处理完 idx，就跳到 idx + stride 继续处理
    for (int i = idx; i < n; i += stride) {
        d_c[i] = d_a[i] + d_b[i];
    }
}

int main() {
    // 定义数组大小（字节）
    size_t bytes = N * sizeof(float);

    // 计时变量
    cudaEvent_t start, stop;
    float elapsedTime, totalTime;
    
    // 创建CUDA事件用于计时
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    // 记录开始时间（总时间）
    cudaEventRecord(start, 0);

    // --- 1. Host (CPU) 内存分配与初始化 ---
    float *h_a = (float *)malloc(bytes);
    float *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes);
    
    // 初始化数据
    for (int i = 0; i < N; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    // --- 2. Device (GPU) 显存分配 ---
    float *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, bytes);
    cudaMalloc(&d_b, bytes);
    cudaMalloc(&d_c, bytes);

    // --- 3. 将数据从 Host 拷贝到 Device ---
    // 参数顺序：目标，源，大小，方向
    cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice);

    // --- 4. 启动 Kernel (配置执行参数) ---
    int blockSize = 256;    // 每个 Block 包含 256 个线程
    // Grid 大小 = 总元素 N 除以 Block 大小，向上取整
    int blockPerGrid = 4096;    // 固定 Grid 中的 Block 数量

    printf("Launching kernel with gridSize = %d, blockSize= %d\n", blockPerGrid, blockSize);

    // 记录GPU执行开始时间
    cudaEventRecord(start, 0);
    
    // 启动！
    vector_add <<<blockPerGrid, blockSize>>>(d_a, d_b, d_c, N);
    
    // 记录GPU执行结束时间
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    
    // 计算GPU执行时间
    cudaEventElapsedTime(&elapsedTime, start, stop);
    printf("GPU kernel execution time: %.3f ms\n", elapsedTime);

    // --- 5. 将结果从 Device 拷回 Host ---
    // 这一步会自动等待 GPU 计算完成（隐式同步）
    cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);

    // --- 6. 验证结果 ---
    // 随便抽查几个数
    float maxError = 0.0f;
    for (int i = 0; i < N; i++) {
        // 理论上 1.0 + 2.0 应该等于 3.0
        float diff = h_c[i] - 3.0f;
        if (diff < 0) diff = -diff; // 取绝对值
        if (diff > maxError) maxError = diff;
    }
    printf("Max error: %f\n", maxError);
    if (maxError < 1e-5) printf("Test PASSED\n");
    else printf("Test FAILED\n");
    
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