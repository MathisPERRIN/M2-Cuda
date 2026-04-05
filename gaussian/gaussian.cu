#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>

using namespace std;

int compute_kernel(int size, float sigma, float *out_kernel, int dim = 2)
{
  float base[size];
  int start = -(size - 1) / 2;
  for (int i = 0; i < size; i++)
  {
    base[i] = (start + i) * (start + i);
    base[i] = exp(-base[i] / (2 * sigma * sigma));
  }
  float sum = 0;
  switch (dim)
  {
  case 1:
    for (int i = 0; i < size; i++)
    {
      sum += base[i];
    }
    for (int i = 0; i < size; i++)
    {
      out_kernel[i] = base[i] / sum;
    }
    break;
  case 2:
  default:
    for (int i = 0; i < size; i++)
    {
      for (int j = 0; j < size; j++)
      {
        out_kernel[i * size + j] = base[i] * base[j];
        sum += out_kernel[i * size + j];
      }
    }
    for (int i = 0; i < size; i++)
    {
      for (int j = 0; j < size; j++)
      {
        out_kernel[i * size + j] /= sum;
      }
    }
    break;
  }
  return 0;
}

#define KERNEL_SIZE 9
#define SIGMA 5

__global__ void gaussianX(uchar *m_in_c, uchar *m_temp_c, int rows, int cols, int channels, float *kernel_c, int kernel_size, int shift)
{
  // Get your bearings
  auto x = blockDim.x * blockIdx.x + threadIdx.x;
  auto y = blockDim.y * blockIdx.y + threadIdx.y;
  // Do the work
  if (x >= shift && x < cols - shift)
  {
    for (int c = 0; c < channels; c++)
    {
      float value_out = 0;
      for (int i = 0; i < kernel_size; i++)
      {
        value_out += kernel_c[i] * m_in_c[(y * cols + (x - shift + i)) * channels + c];
      }
      m_temp_c[(y * cols + (x - shift)) * channels + c] = min(max(value_out, 0.0f), 255.0f);
    }
  }
  // Take a break
}

__global__ void gaussianY(uchar *m_temp_c, uchar *m_out_c, int rows, int cols, int channels, float *kernel_c, int kernel_size, int shift)
{
  // Check your mails
  auto x = blockDim.x * blockIdx.x + threadIdx.x;
  auto y = blockDim.y * blockIdx.y + threadIdx.y;
  // Get back to work
  if (x >= shift && x < cols - shift && y >= shift && y < rows - shift)
  {
    for (int c = 0; c < channels; c++)
    {
      float value_out = 0;
      for (int i = 0; i < kernel_size; i++)
      {
        value_out += kernel_c[i] * m_temp_c[((y - shift + i) * cols + (x - shift)) * channels + c];
      }
      m_out_c[((y - shift) * cols + (x - shift)) * channels + c] = min(max(value_out, 0.0f), 255.0f);
    }
  }
  // Get off work
}

int main()
{
  int kernel_size = KERNEL_SIZE;
  float sigma = SIGMA;

  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED);

  // Kernel -> Not doing it on GPU since there's a sum of all elements in the middle and it's smol and it's a one-time cost
  float kernel[kernel_size];
  compute_kernel(kernel_size, sigma, kernel, 1);

  int shift = (kernel_size - 1) / 2;
  int in_size = m_in.rows * m_in.cols * m_in.channels() * sizeof(uchar);
  int temp_size = m_in.rows * (m_in.cols - 2 * shift) * m_in.channels() * sizeof(uchar);
  int out_size = (m_in.rows - 2 * shift) * (m_in.cols - 2 * shift) * m_in.channels() * sizeof(uchar);

  // Prepare GPU
  uchar *m_in_c, *m_temp_c, *m_out_c;
  float *kernel_c;

  cudaMalloc(&m_in_c, in_size);
  cudaMalloc(&m_temp_c, temp_size);
  cudaMalloc(&m_out_c, out_size);
  cudaMalloc(&kernel_c, kernel_size * kernel_size * sizeof(float));

  cudaMemcpy(m_in_c, m_in.data, in_size, cudaMemcpyHostToDevice);
  cudaMemcpy(kernel_c, kernel, kernel_size * kernel_size * sizeof(float), cudaMemcpyHostToDevice);

  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  int block = prop.maxThreadsPerBlock;
  int grid = (temp_size + block - 1) / block; // No need for full starting image since no work done on borders

  // Work
  gaussianX<<<grid, block>>>(m_in_c, m_temp_c, m_in.rows, m_in.cols, m_in.channels(), kernel_c, kernel_size, shift);
  gaussianX<<<grid, block>>>(m_temp_c, m_out_c, m_in.rows, m_in.cols, m_in.channels(), kernel_c, kernel_size, shift);

  // Profit
  cv::Mat m_out = cv::Mat::zeros(m_in.rows - 2 * shift, m_in.cols - 2 * shift, CV_8UC3);
  cudaMemcpy(m_out.data, m_out_c, out_size, cudaMemcpyDeviceToHost);
  cv::imwrite("out_cu.jpg", m_out);
  cudaMemcpy(m_out.data, m_out_c, out_size, cudaMemcpyDeviceToHost);
  cv::imwrite("out_cu.jpg", m_out);

  // Let it go
  cudaFree(m_in_c);
  cudaFree(m_temp_c);
  cudaFree(m_out_c);
  cudaFree(kernel_c);

  return 0;
}