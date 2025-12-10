#include <stdio.h>
#include <cuda_runtime.h>

// __global__ 告诉编译器：这个函数在 GPU 跑，由 CPU 调用
__global__ void hello_from_gpu() {
    // blockIdx: 当前线程块的索引
    // threadIdx: 当前线程在块内的索引
    printf("Hello from GPU! Block %d, Thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    printf("Hello from CPU!\n");
    
    // 启动 Kernel
    // <<<GridSize, BlockSize>>>
    // 这里启动 2 个 Block，每个 Block 有 4 个 Thread，共 8 个线程并发
    hello_from_gpu<<<2, 4>>>();

    // 显式同步
    // CPU 和 GPU 是异步的。如果不加这就退出了，CPU 可能还没来得及把 GPU 的 printf 输出打印出来
    cudaError_t err = cudaDeviceSynchronize();

    // 简单的错误检查
    if (err != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(err));
    }

    return 0;
}