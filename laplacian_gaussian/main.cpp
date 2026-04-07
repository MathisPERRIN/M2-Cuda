#include <opencv2/opencv.hpp>

#include <vector>
#include <chrono>

#define KERNEL_SIZE 9
#define SIGMA 1.8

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

uchar grayscale(cv::Mat m_in, int x, int y)
{
  uchar R = m_in.at<cv::Vec3b>(y, x)[0];
  uchar G = m_in.at<cv::Vec3b>(y, x)[1];
  uchar B = m_in.at<cv::Vec3b>(y, x)[2];

  uchar value = (307 * R + 604 * G + 113 * B) / 1024;
  return value;
}

int main(int argc, char *argv[])
{
  int kernel_size = KERNEL_SIZE;
  float sigma = SIGMA;

  cv::Mat m_in = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
  cv::Mat m_gray(m_in.rows, m_in.cols, CV_8UC1);

  // Grayscale
  for (int y = 0; y < m_in.rows; y++)
  {
    for (int x = 0; x < m_in.cols; x++)
    {
      uchar value = grayscale(m_in, x, y);
      m_gray.at<uchar>(y, x) = value;
    }
  }

  // Kernel
  float kernel[kernel_size * kernel_size];
  compute_kernel(kernel_size, sigma, kernel);
  int shift = (kernel_size - 1) / 2;
  cv::Mat m_out = cv::Mat(m_in.rows - 2 * shift, m_in.cols - 2 * shift, CV_8UC1);

  // LoG
  for (int y = shift; y < m_gray.rows - shift; y++)
  {
    for (int x = shift; x < m_gray.cols - shift; x++)
    {
      float value_out = 0;
      for (int ky = 0; ky < kernel_size; ky++)
        for (int kx = 0; kx < kernel_size; kx++)
          value_out += kernel[ky * kernel_size + kx] * (float)m_gray.at<uchar>(y - shift + ky, x - shift + kx);

      m_out.at<uchar>(y - shift, x - shift) = cv::saturate_cast<uchar>(value_out);
    }
  }

  cv::imwrite("out.jpg", m_out);

  return 0;
}
