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

uchar grayscale(cv::Mat m_in, int x, int y)
{
  uchar R = m_in.at<cv::Vec3b>(y, x)[0];
  uchar G = m_in.at<cv::Vec3b>(y, x)[1];
  uchar B = m_in.at<cv::Vec3b>(y, x)[2];

  uchar value = (307 * R + 604 * G + 113 * B) / 1024;
  return value;
}

int main()
{
  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED);
  auto rgb = m_in.data;

  std::vector<unsigned char> g(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_temp(m_in.rows * m_in.cols);
  cv::Mat m_out(m_in.rows, m_in.cols, CV_8UC1, g.data());
  cv::Mat m_temp(m_in.rows, m_in.cols, CV_8UC1, g_temp.data());

  // Grayscale
  for (int y = 0; y < m_in.rows; y++)
  {

    for (int x = 0; x < m_in.cols; x++)
    {
      uchar value = grayscale(m_in, x, y);
      m_temp.at<uchar>(y, x) = value;
    }
  }

  // Emboss
  for (int y = 1; y < m_temp.rows - 1; y++)
  {

    for (int x = 1; x < m_temp.cols - 1; x++)
    {

      uchar value_ul = m_temp.at<uchar>(y - 1, x - 1);
      uchar value_u = m_temp.at<uchar>(y - 1, x);
      uchar value_ur = m_temp.at<uchar>(y - 1, x + 1);
      uchar value_l = m_temp.at<uchar>(y, x - 1);
      uchar value = m_temp.at<uchar>(y, x);
      uchar value_r = m_temp.at<uchar>(y, x + 1);
      uchar value_dl = m_temp.at<uchar>(y + 1, x - 1);
      uchar value_d = m_temp.at<uchar>(y + 1, x);
      uchar value_dr = m_temp.at<uchar>(y + 1, x + 1);

      // KERNEL
      float k[9] = {
          0, -1, 0,
          -1, 4.5, -1,
          0, -1, 0};

      uchar value_out = k[0] * value_ul + k[1] * value_u + k[2] * value_ur +
                        k[3] * value_l + k[4] * value + k[5] * value_r +
                        k[6] * value_dl + k[7] * value_d + k[8] * value_dr;
      value_out += 128;
      m_out.at<uchar>(y, x) = value_out;
    }
  }

  cv::imwrite("out.jpg", m_out);

  return 0;
}
