#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>

uchar grayscale(cv::Mat m_in, int x, int y)
{
  uchar R = m_in.at<cv::Vec3b>(y, x)[0];
  uchar G = m_in.at<cv::Vec3b>(y, x)[1];
  uchar B = m_in.at<cv::Vec3b>(y, x)[2];

  uchar value = (307 * R + 604 * G + 113 * B) / 1024;
  return value;
}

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

#define KERNEL_SIZE 5
#define SIGMA 2.5

int main()
{

  int kernel_size = KERNEL_SIZE;
  float sigma = SIGMA;

  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED);
  auto rgb = m_in.data;

  std::vector<unsigned char> g(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_gray(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_temp_x(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_temp_y(m_in.rows * m_in.cols);
  cv::Mat m_gray(m_in.rows, m_in.cols, CV_8UC1, g_gray.data());
  cv::Mat m_temp_x(m_in.rows, m_in.cols, CV_32SC1, cv::Scalar(0));
  cv::Mat m_temp_y(m_in.rows, m_in.cols, CV_32SC1, cv::Scalar(0));

  // Kernel
  float kernel[kernel_size];
  compute_kernel(kernel_size, sigma, kernel, 1);
  uchar tmp;
  cv::Mat m_temp(m_in.rows, m_in.cols - (kernel_size - 1) / 2, m_in.type());
  cv::Mat m_out(m_in.rows - (kernel_size - 1) / 2, m_in.cols - (kernel_size - 1) / 2, m_in.type());
  std::cout << "ok here" << std::endl;

  // Gaussian X
  for (int y = 1; y < m_in.rows; y++)
  {
    for (int x = 1; x < m_in.cols - (kernel_size - 1) / 2; x++)
    {
      for (int c = 0; c < m_in.channels(); c++)
      {
        int value_out = 0;
        for (int i = -(kernel_size - 1) / 2; i < (kernel_size - 1) / 2; i++)
        {
          tmp = m_in.at<cv::Vec3b>(y, x + i)[c];
          value_out += kernel[i] * tmp;
        }
        m_temp.at<cv::Vec3b>(y, x)[c] = value_out;
      }
    }
  }

  std::cout << "ok here" << std::endl;
  // Gaussian Y
  for (int y = 1; y < m_in.rows - (kernel_size - 1) / 2; y++)
  {
    for (int x = 1; x < m_in.cols - (kernel_size - 1) / 2; x++)
    {
      for (int c = 0; c < m_in.channels(); c++)
      {
        int value_out = 0;
        for (int i = -(kernel_size - 1) / 2; i < (kernel_size - 1) / 2; i++)
        {
          tmp = m_temp.at<cv::Vec3b>(y + i, x)[c];
          value_out += kernel[i] * tmp;
        }
        m_out.at<cv::Vec3b>(y, x)[c] = value_out;
      }
    }
  }

  std::cout << "ok here" << std::endl;
  cv::imwrite("out.jpg", m_out);
  std::cout << "ok here" << std::endl;

  return 0;
}
