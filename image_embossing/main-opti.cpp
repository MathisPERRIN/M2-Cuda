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

  cv::Mat kernel_emboss = (cv::Mat_<double>(3,3) << 1, 0, 0, 0, 0, 0, 0, 0, -1);
  cv::filter2D(m_temp, m_out, -1 , kernel_emboss, cv::Point(-1, -1), 128, 4);

  // Fin chrono
  auto end = std::chrono::system_clock::now();
  auto elapsed = end - start;
  float elapsed_float = (float)elapsed.count();
  std::cout << elapsed_float/1000000 << endl;

  cv::imwrite("out_opti.jpg", m_out);

  return 0;
}
