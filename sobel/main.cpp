using namespace std;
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

int main()
{
  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED);
  auto rgb = m_in.data;

  std::vector<unsigned char> g(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_gray(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_temp_x(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_temp_y(m_in.rows * m_in.cols);
  cv::Mat m_out(m_in.rows, m_in.cols, CV_8UC1, g.data());
  cv::Mat m_gray(m_in.rows, m_in.cols, CV_8UC1, g_gray.data());
  cv::Mat m_temp_x(m_in.rows, m_in.cols, CV_32SC1, cv::Scalar(0));
  cv::Mat m_temp_y(m_in.rows, m_in.cols, CV_32SC1, cv::Scalar(0));

  // Grayscale
  for (int y = 0; y < m_in.rows; y++)
  {

    for (int x = 0; x < m_in.cols; x++)
    {
      uchar value = grayscale(m_in, x, y);
      m_gray.at<uchar>(y, x) = value;
    }
  }

  // Sobel X
  for (int y = 1; y < m_gray.rows - 1; y++)
  {

    for (int x = 1; x < m_gray.cols - 1; x++)
    {

      uchar value_ul = m_gray.at<uchar>(y - 1, x - 1);
      uchar value_u = m_gray.at<uchar>(y - 1, x);
      uchar value_ur = m_gray.at<uchar>(y - 1, x + 1);
      uchar value_l = m_gray.at<uchar>(y, x - 1);
      uchar value = m_gray.at<uchar>(y, x);
      uchar value_r = m_gray.at<uchar>(y, x + 1);
      uchar value_dl = m_gray.at<uchar>(y + 1, x - 1);
      uchar value_d = m_gray.at<uchar>(y + 1, x);
      uchar value_dr = m_gray.at<uchar>(y + 1, x + 1);

      // KERNEL
      float k[9] = {
          -1, 0, 1,
          -2, 0, 2,
          -1, 0, 1};

      int value_out = k[0] * value_ul + k[1] * value_u + k[2] * value_ur +
                      k[3] * value_l + k[4] * value + k[5] * value_r +
                      k[6] * value_dl + k[7] * value_d + k[8] * value_dr;
      m_temp_x.at<int>(y, x) = value_out;
    }
  }

  // Sobel Y
  for (int y = 1; y < m_gray.rows - 1; y++)
  {

    for (int x = 1; x < m_gray.cols - 1; x++)
    {

      uchar value_ul = m_gray.at<uchar>(y - 1, x - 1);
      uchar value_u = m_gray.at<uchar>(y - 1, x);
      uchar value_ur = m_gray.at<uchar>(y - 1, x + 1);
      uchar value_l = m_gray.at<uchar>(y, x - 1);
      uchar value = m_gray.at<uchar>(y, x);
      uchar value_r = m_gray.at<uchar>(y, x + 1);
      uchar value_dl = m_gray.at<uchar>(y + 1, x - 1);
      uchar value_d = m_gray.at<uchar>(y + 1, x);
      uchar value_dr = m_gray.at<uchar>(y + 1, x + 1);

      // KERNEL
      float k[9] = {
          -1, -2, -1,
          0, 0, 0,
          1, 2, 1};

      int value_out = k[0] * value_ul + k[1] * value_u + k[2] * value_ur +
                      k[3] * value_l + k[4] * value + k[5] * value_r +
                      k[6] * value_dl + k[7] * value_d + k[8] * value_dr;
      m_temp_y.at<int>(y, x) = value_out;
    }
  }

  // Magnitude finale
  for (int y = 1; y < m_gray.rows - 1; y++)
  {
    for (int x = 1; x < m_gray.cols - 1; x++)
    {
      int gx = m_temp_x.at<int>(y, x);
      int gy = m_temp_y.at<int>(y, x);

      int mag = sqrt((gx * gx + gy * gy));
      m_out.at<uchar>(y, x) = (uchar)std::min(mag, 255);
    }
  }

  cv::imwrite("out.jpg", m_out);

  return 0;
}
