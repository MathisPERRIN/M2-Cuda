#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>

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

  // Kernel
  float kernel[kernel_size];
  compute_kernel(kernel_size, sigma, kernel, 1);
  int shift = (kernel_size - 1) / 2;
  uchar tmp;
  cv::Mat m_temp = cv::Mat::zeros(m_in.rows, m_in.cols - 2 * shift, CV_8UC3);
  cv::Mat m_out = cv::Mat::zeros(m_in.rows - 2 * shift, m_in.cols - 2 * shift, CV_8UC3);
  std::cout << "ok here" << std::endl;

  // Gaussian X
  for (int y = 0; y < m_in.rows; y++)
  {
    for (int x = shift; x < m_in.cols - shift; x++)
    {
      for (int c = 0; c < m_in.channels(); c++)
      {
        int value_out = 0;
        for (int i = -shift; i < shift; i++)
        {
          value_out += kernel[i] * m_in.at<cv::Vec3b>(y, x + i)[c];
        }
        m_temp.at<cv::Vec3b>(y, x - shift)[c] = value_out;
      }
    }
  }

  std::cout << "ok here" << std::endl;

  // Gaussian Y
  for (int y = shift; y < m_temp.rows - shift; y++)
  {
    for (int x = 0; x < m_temp.cols; x++)
    {
      for (int c = 0; c < m_temp.channels(); c++)
      {
        int value_out = 0;
        for (int i = -shift; i < shift; i++)
        {
          value_out += kernel[i] * m_temp.at<cv::Vec3b>(y + i, x)[c];
        }
        m_out.at<cv::Vec3b>(y - shift, x)[c] = value_out;
      }
    }
  }

  double minVal, maxVal;
  cv::minMaxLoc(m_in, &minVal, &maxVal);
  std::cout << minVal << " " << maxVal << std::endl;
  cv::minMaxLoc(m_temp, &minVal, &maxVal);
  std::cout << minVal << " " << maxVal << std::endl;
  cv::minMaxLoc(m_out, &minVal, &maxVal);
  std::cout << minVal << " " << maxVal << std::endl;

  std::cout << "ok here" << std::endl;
  cv::imwrite("out.jpg", m_out);
  std::cout << "ok here" << std::endl;

  return 0;
}
