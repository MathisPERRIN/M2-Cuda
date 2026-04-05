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

int main(int argc, char *argv[])
{
  cv::Mat m_in = cv::imread(argv[1], cv::IMREAD_UNCHANGED);
  auto rgb = m_in.data;

  std::vector<unsigned char> g(m_in.rows * m_in.cols);
  std::vector<unsigned char> g_temp(m_in.rows * m_in.cols);

  // Début chrono
  auto start = std::chrono::system_clock::now();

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
      int k[9] = {
          1, 0, 0,
          0, 0, 0,
          0, 0, -1};

      uchar value_out = k[0] * value_ul + k[1] * value_u + k[2] * value_ur +
                        k[3] * value_l + k[4] * value + k[5] * value_r +
                        k[6] * value_dl + k[7] * value_d + k[8] * value_dr;
      value_out += 128;
      m_out.at<uchar>(y, x) = value_out;
    }
  }

  // Fin chrono
  auto end = std::chrono::system_clock::now();
  auto elapsed = end - start;
  float elapsed_float = (float)elapsed.count();
  std::cout << elapsed_float/1000000 << endl;

  cv::imwrite("out.jpg", m_out);

  return 0;
}
