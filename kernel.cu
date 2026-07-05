// Import iostream so we can print status messages to the console
#include <iostream>
// Import the CUDA runtime so we can allocate GPU memory and launch kernels
#include <cuda_runtime.h>
// Import cmath for sin/cos when building the rotation matrix
#include <cmath>

// One point in 2D space, for example a sensor detection given as (x, y)
struct Point2D {
    float x;
    float y;
};

// Small helper macro so every CUDA call gets checked for errors without
// having to repeat the same if-statement after every single call
#define CUDA_CHECK(result) { checkCudaError((result), __FILE__, __LINE__); }
inline void checkCudaError(cudaError_t result, const char *file, int line, bool should_exit = true) {
    if (result != cudaSuccess) {
        std::cerr << "CUDA error: " << cudaGetErrorString(result) << " at " << file << ":" << line << std::endl;
        if (should_exit) exit(result);
    }
}

// Runs on the GPU. Each thread grabs one point, applies the 2x3 transform matrix
// to rotate and shift it, and writes the result out. Running one thread per point
// means all the points get transformed at the same time instead of one at a time in a loop.
__global__ void transformPoints(const Point2D* input_points, Point2D* output_points, const float* matrix, int total_points) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < total_points) {
        float x = input_points[i].x;
        float y = input_points[i].y;

        // Standard 2D affine transform: rotate then shift
        output_points[i].x = matrix[0] * x + matrix[1] * y + matrix[2];
        output_points[i].y = matrix[3] * x + matrix[4] * y + matrix[5];
    }
}

int main() {
    const int NUM_POINTS = 1024;
    size_t points_bytes = NUM_POINTS * sizeof(Point2D);
    size_t matrix_bytes = 6 * sizeof(float);

    std::cout << "Setting up sample points on the host (CPU) side..." << std::endl;

    // Make up some sample points to transform, just increasing x/y values for a simple test
    Point2D* host_input = (Point2D*)malloc(points_bytes);
    Point2D* host_output = (Point2D*)malloc(points_bytes);
    for (int i = 0; i < NUM_POINTS; ++i) {
        host_input[i].x = static_cast<float>(i * 1.5);
        host_input[i].y = static_cast<float>(i * 0.75);
    }

    // Build a matrix that rotates everything 45 degrees and then shifts it by (100, 100)
    float host_matrix[6];
    float angle_radians = 45.0f * (3.1415926535f / 180.0f);
    host_matrix[0] = cos(angle_radians);  host_matrix[1] = -sin(angle_radians); host_matrix[2] = 100.0f;
    host_matrix[3] = sin(angle_radians);  host_matrix[4] = cos(angle_radians);  host_matrix[5] = 100.0f;

    // Allocate matching memory on the GPU (device) side
    Point2D *device_input, *device_output;
    float *device_matrix;
    CUDA_CHECK(cudaMalloc((void**)&device_input, points_bytes));
    CUDA_CHECK(cudaMalloc((void**)&device_output, points_bytes));
    CUDA_CHECK(cudaMalloc((void**)&device_matrix, matrix_bytes));

    // Copy the points and the matrix from CPU memory over to GPU memory
    CUDA_CHECK(cudaMemcpy(device_input, host_input, points_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_matrix, host_matrix, matrix_bytes, cudaMemcpyHostToDevice));

    // Split the 1024 points into blocks of 256 threads each
    int threads_per_block = 256;
    int num_blocks = (NUM_POINTS + threads_per_block - 1) / threads_per_block;

    std::cout << "Running the transform on the GPU..." << std::endl;
    transformPoints<<<num_blocks, threads_per_block>>>(device_input, device_output, device_matrix, NUM_POINTS);
    CUDA_CHECK(cudaGetLastError());
    // Wait here until the GPU finishes before reading the results back
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy the transformed points back from GPU memory to CPU memory
    CUDA_CHECK(cudaMemcpy(host_output, device_output, points_bytes, cudaMemcpyDeviceToHost));

    std::cout << "Done. Example point 500:" << std::endl;
    std::cout << "  before: (" << host_input[500].x << ", " << host_input[500].y << ")" << std::endl;
    std::cout << "  after:  (" << host_output[500].x << ", " << host_output[500].y << ")" << std::endl;

    // Clean up GPU and CPU memory
    cudaFree(device_input);
    cudaFree(device_output);
    cudaFree(device_matrix);
    free(host_input);
    free(host_output);

    return 0;
}
