#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>

using namespace std;

#define KERNEL_SIZE 9
#define SIGMA 5

__constant__ float kernel_c[KERNEL_SIZE * KERNEL_SIZE];

__global__ void grayscale(uchar *grey, uchar *rgb, int cols)
{
  auto x = blockDim.x * blockIdx.x + threadIdx.x;
  auto y = blockDim.y * blockIdx.y + threadIdx.y;
  auto i = y * cols + x;

  grey[i] = (307 * rgb[3 * i] + 604 * rgb[3 * i + 1] + 113 * rgb[3 * i + 2]) / 1024;
  // printf("%d %d %d %d %d\n", i, rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], grey[i]);
}

__global__ void LoG(uchar *m_in_c, uchar *m_out_c, int rows_out, int cols_out, int shift)
{
  // Get your bearings
  auto x = blockDim.x * blockIdx.x + threadIdx.x;
  auto y = blockDim.y * blockIdx.y + threadIdx.y;
  // Do the work

  float value_out = 0;
  if (x < cols_out && y < rows_out) {
    for (int ky = 0; ky < KERNEL_SIZE; ky++) {
      for (int kx = 0; kx < KERNEL_SIZE; kx++) {
        int a = kernel_c[ky * KERNEL_SIZE + kx];
        int b = (y - shift + ky) * (cols_out + 2 * shift) + (x - shift + kx);
        int c = m_in_c[b];
        value_out +=  a*c;
      }
    }
  }

  m_out_c[(y - shift) * cols_out + (x - shift)] = min(max(value_out, 0.0f), 255.0f);
}
// Take a break

int compute_kernel(int size, float sigma, float *out_kernel)
{
  int start = -(size - 1) / 2;
  float sum = 0.;
  for (int y = 0; y < size; y++)
  {
    for (int x = 0; x < size; x++)
    {
      float local = (start + x) * (start + x) + (start + y) * (start + y);
      local /= (2 * sigma * sigma);
      out_kernel[y * size + x] = (1 - local) * exp(-local);
      sum += out_kernel[y * size + x];
    }
  }
  for (int y = 0; y < size; y++)
  {
    for (int x = 0; x < size; x++)
    {
      out_kernel[y * size + x] /= sum;
    }
  }
  return 0;
}

int main(int argc, char *argv[])
{
  int kernel_size = KERNEL_SIZE;
  float sigma = SIGMA;

  cv::Mat m_in = cv::imread(argv[1], cv::IMREAD_UNCHANGED );

  // Kernel
  float kernel[kernel_size * kernel_size];
  compute_kernel(kernel_size, sigma, kernel);

  int shift = (kernel_size - 1) / 2;
  int in_size = m_in.rows * m_in.cols * m_in.channels() * sizeof(uchar);
  int grey_size = m_in.rows * m_in.cols * sizeof(uchar);
  int out_size = (m_in.rows - 2 * shift) * (m_in.cols - 2 * shift) * sizeof(uchar);

  // Prepare GPU
  uchar *m_in_c, *m_grey_c, *m_out_c;

  dim3 block(32, 32);
  dim3 grid((m_in.cols + block.x - 1) / block.x, (m_in.rows + block.y - 1) / block.y);

  cudaEvent_t start, stop;
  float elapsed_time;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start, 0);

  cudaMalloc(&m_in_c, in_size);
  cudaMalloc(&m_grey_c, grey_size);
  cudaMalloc(&m_out_c, out_size);

  cudaMemcpy(m_in_c, m_in.data, in_size, cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(kernel_c, kernel, kernel_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice);

  // Work
  printf("ok here \n");
  grayscale<<<grid, block>>>(m_grey_c, m_in_c, m_in.cols);
  cudaDeviceSynchronize();
  cv::Mat m_grey = cv::Mat(m_in.rows, m_in.cols, CV_8UC1);
  cudaMemcpy(m_grey.data, m_grey_c, grey_size, cudaMemcpyDeviceToHost);
  printf("ok here \n");
  cudaDeviceSynchronize();
  LoG<<<grid, block>>>(m_grey_c, m_out_c, (m_in.rows - 2 * shift), (m_in.cols - 2 * shift), shift);
  cudaDeviceSynchronize();
  printf("ok here \n");

  // Profit
  cv::Mat m_out = cv::Mat(m_in.rows - 2 * shift, m_in.cols - 2 * shift, CV_8UC1);
  cudaMemcpy(m_out.data, m_out_c, out_size, cudaMemcpyDeviceToHost);

  cv::Mat m_gray = cv::Mat(m_in.rows, m_in.cols, CV_8UC1);
  cudaMemcpy(m_grey.data, m_grey_c, grey_size, cudaMemcpyDeviceToHost);

  cudaEventRecord(stop, 0);
  cudaEventSynchronize(stop);
  cudaEventElapsedTime(&elapsed_time, start, stop);
  std::cout /* << "Timing (ms) = " */ << elapsed_time << " ";
  std::cout << std::endl;
  cv::imwrite("gray_cu.jpg", m_grey);

  cv::imwrite("out_cu.jpg", m_out);

  // Let it go
  cudaFree(m_in_c);
  cudaFree(m_grey_c);
  cudaFree(m_out_c);
  cudaFree(kernel_c);

  return 0;
}