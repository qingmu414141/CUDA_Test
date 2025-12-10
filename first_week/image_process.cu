#include <iostream>
#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>

// 错误检查宏，写 CUDA 必备
#define CHECK_CUDA(call) \
    { \
        const cudaError_t error = call; \
        if (error != cudaSuccess)   \
        {   \
            std::cerr << "Error: " << __FILE__ << ":" << __LINE__ << ", " \
                << cudaGetErrorString(error) << std::endl;  \
            exit(1);    \
        }   \
    }

// ---------------------------------------------------------
// Kernel 1: 彩色转灰度 (BGR -> Gray)
// ---------------------------------------------------------
// OpenCV 默认读取格式为 BGR
// 公式: Y = 0.114*B + 0.587*G + 0.299*R
__global__ void bgrToGrayKernel(const unsigned char* input, unsigned char* output, int width, int height) {
    // 2D 网格计算 x (列) 和 y (行)
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // 边界检查：防止越界访问
    if (x < width && y < height) {
        // 计算一维索引
        // 输入图像有 3 个通道 (BGR)，所以索引要乘 3
        int idx_in = (y * width + x) * 3;
        // 输出图像只有 1 个通道
        int idx_out = y * width + x;

        unsigned char b = input[idx_in];
        unsigned char g = input[idx_in + 1];
        unsigned char r = input[idx_in + 2];

        // 浮点计算后转换回 uint8
        output[idx_out] = static_cast<unsigned char>(0.14f * b + 0.587f *g + 0.299f * r);
    }
}

// ---------------------------------------------------------
// Kernel 2: 简单的 3x3 均值模糊 (Box Blur)
// ---------------------------------------------------------
// 这是一个"朴素"实现，直接访问全局内存，效率一般，但逻辑最简单
__global__ void blurKernel(const unsigned char* input, unsigned char* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        int pixVal = 0;
        int pixels = 0;
        
        // 遍历 3x3 邻域
        for (int blurRow = -1; blurRow <= 1; ++blurRow) {
            for (int blurCol = -1; blurCol <= 1; ++blurCol) {
                int curRow = y + blurRow;
                int curCol = x + blurCol;

                // 检查邻域像素是否在图像范围内
                if (curRow >= 0 && curRow < height && curCol >= 0 && curCol < width) {
                    pixVal += input[curRow * width + curCol];
                    pixels++;
                }
            }
        }
        // 写入结果
        output[y * width + x] = static_cast<unsigned char>(pixVal / pixels);
    }
}

int main() {
    // 1. 使用 OpenCV 读取图片
    std::string imagePath = "bag.png";
    cv::Mat imgHost = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (imgHost.empty()) {
        std::cerr << "Cannot load image: " << imagePath << std::endl;
        return -1;
    }

    int width = imgHost.cols;
    int height = imgHost.rows;
    size_t numPixels = width * height;

    // 2. 准备 Host 端内存
    // imgHost.data 已经是 BGR 数据    
    cv::Mat grayHost(height, width, CV_8UC1);   // 用于存放灰度结果
    cv::Mat blurHost(height, width, CV_8UC1);   // 用于存放模糊结果

    // 3. 分配 Device 端内存
    unsigned char *d_input, *d_gray, *d_blur;
    CHECK_CUDA(cudaMalloc((void**)&d_input, numPixels * 3 * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc((void**)&d_gray, numPixels * sizeof(unsigned char)));
    CHECK_CUDA(cudaMalloc((void**)&d_blur, numPixels * sizeof(unsigned char)));

    // 4. 数据拷贝 Host -> Device
    CHECK_CUDA(cudaMemcpy(d_input, imgHost.data, numPixels * 3 * sizeof(unsigned char), cudaMemcpyHostToDevice));

    // 5. 定义 Grid 和 Block
    // 对于图像处理，通常用 2D block，例如 32x32 = 1024 线程
    dim3 blockSize(32, 32);
    // Grid 尺寸向上取整： (width + 31) / 32
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, 
                    (height + blockSize.y - 1) / blockSize.y);

    std::cout << "Image Size: " << width << "x" << height << std::endl;
    std::cout << "Grid Size: " << gridSize.x << "x" << gridSize.y << std::endl;
    std::cout << "Block Size: " << blockSize.x << "x" << blockSize.y << std::endl;

    // 6. 执行 Kernel 1: 灰度化
    bgrToGrayKernel <<<gridSize, blockSize>>>(d_input, d_gray, width, height);
    CHECK_CUDA(cudaGetLastError()); // 检查启动错误
    CHECK_CUDA(cudaDeviceSynchronize()); // 同步
    
    // 7. 执行 Kernel 2: 模糊 (使用上一步的灰度图作为输入)
    blurKernel<<<gridSize, blockSize>>>(d_gray, d_blur, width, height);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // 8. 数据拷贝 Device -> Host
    CHECK_CUDA(cudaMemcpy(grayHost.data, d_gray, numPixels * sizeof(unsigned char), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(blurHost.data, d_blur, numPixels * sizeof(unsigned char), cudaMemcpyDeviceToHost));

    // 9. 保存/显示结果
    cv::imwrite("output_gray.jpg", grayHost);
    cv::imwrite("output_blur.jpg", blurHost);
    std::cout << "Processing done! Saved output_gray.jpg and output_blur.jpg" << std::endl;

    // 10. 释放显存
    cudaFree(d_input);
    cudaFree(d_gray);
    cudaFree(d_blur);

    return 0;
}