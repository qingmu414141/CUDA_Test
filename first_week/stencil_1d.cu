#include <iostream>
#include <vector>
#include <cuda_runtime.h>

// 定义常量
#define BLOCK_SIZE 256
#define RADIUS 3 // 卷积半径，比如 RADIUS=1 表示取左右各1个，核大小为 3
#define MASK_LENGTH (2 * RADIUS + 1)

// --- 考点：进阶 ---
// 使用 Constant Memory 存储卷积核权重
// 这一部分内存位于显存，但有专门的片上缓存，对所有线程读取相同数据非常快
__constant__ float c_mask[MASK_LENGTH];

// --- 核心 Kernel ---
__global__ void stencil_1d_kernel(const float *in, float *out, int n) {
    // Shared Memory 大小 = Block大小 + 左右两边的 Halo
    __shared__ float s_data[BLOCK_SIZE + 2 * RADIUS];

    // 全局索引
    int g_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Shared Memory 中的局部索引 (偏移 RADIUS 以便左侧有空间放 Halo)
    int s_idx = threadIdx.x + RADIUS;

    // 1. 加载中心数据到 Shared Memory
    if (g_idx < n) {
        s_data[s_idx] = in[g_idx];
    } else {
        s_data[s_idx] = 0.0f;   // 越界补0
    }

    // --- 考点：处理 Halo Regions ---

    // 情况 A: 加载左侧 Halo (由 Block 内前 RADIUS 个线程负责)
    if (threadIdx.x < RADIUS) {
        // 如果不是整个数组的最左边，就加载数据；否则补0
        if (g_idx >= RADIUS) {
            s_data[s_idx - RADIUS] = in[g_idx - RADIUS];
        } else {
            s_data[s_idx - RADIUS] = 0.0f; 
        }
    }

    // 情况 B: 加载右侧 Halo (由 Block 内最后 RADIUS 个线程负责)
    if (threadIdx.x >= blockDim.x - RADIUS) {
        // 如果不是整个数组的最右边，就加载数据
        if (g_idx + RADIUS < n) {
            s_data[s_idx + RADIUS] = in[g_idx + RADIUS];
        } else {
            s_data[s_idx + RADIUS] = 0.0f;
        }
    }

    // 等待所有线程完成数据加载
    __syncthreads();

    // 2. 进行卷积计算
    if (g_idx < n) {
        float sum = 0.0f;
        // 遍历卷积核
        for (int i = -RADIUS; i <= RADIUS; ++i) {
            // s_idx 是中心，i 是偏移
            // c_mask 索引需要从 0 开始，所以是 i + RADIUS
            sum += s_data[s_idx + i] * c_mask[i + RADIUS];          
        }
        out[g_idx] = sum;
    }
}

int main() {
    int n = 1 << 20;    // 1M 元素
    size_t bytes = n * sizeof(float);

    // 1. 准备 Host 数据
    std::vector<float> h_in(n);
    std::vector<float> h_out(n);
    std::vector<float> h_mask(MASK_LENGTH);
    
    // 初始化输入数据 (全为1) 和 权重 (如: 0.1, 0.1, ... )
    for (int i = 0; i < n; ++i) h_in[i] = 1.0f;
    for (int i = 0; i < MASK_LENGTH; ++i) h_mask[i] = 0.2f;
    
    // 2. 分配 Device 内存
    float *d_in, *d_out;
    cudaMalloc(&d_in, bytes);
    cudaMalloc(&d_out, bytes);

    // 3. 拷贝数据到 Device
    cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice);

    // --- 考点：设置 Constant Memory ---
    // 使用 cudaMemcpyToSymbol 将 Host 数据拷贝到 Device 的全局符号（__constant__ 变量）
    cudaMemcpyToSymbol(c_mask, h_mask.data(), MASK_LENGTH * sizeof(float));

    // 4. 计算 Grid 和 Block 维度
    int threadsPerBlock = BLOCK_SIZE;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    // 5. 启动 Kernel
    stencil_1d_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_in, d_out, n);
    cudaDeviceSynchronize(); // 等待完成

    // 检查是否有 Kernel 错误
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
        return -1;
    }

    // 6. 拷贝结果回 Host
    cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost);

    // 7. 简单验证 (检查中间某个点)
    // 理论值: mask sum (0.2 * 7 = 1.4) * input (1.0) = 1.4
    std::cout << "Data at index 100: " << h_out[100] << " (Expected ~1.4 for mask size 7)" << std::endl;

    // 清理
    cudaFree(d_in);
    cudaFree(d_out);

    return 0;
}