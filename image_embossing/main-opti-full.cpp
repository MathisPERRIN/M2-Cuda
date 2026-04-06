using namespace std;
#include <opencv2/opencv.hpp>

#include <vector>
#include <chrono>


int main(int argc, char *argv[])
{
  cv::Mat m_in = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
  auto gray = m_in.data;

  std::vector<unsigned char> g(m_in.rows * m_in.cols);

  // Début chrono
  auto start = std::chrono::system_clock::now();

  cv::Mat m_out(m_in.rows, m_in.cols, CV_8UC1, g.data());


  cv::Mat kernel_emboss = (cv::Mat_<double>(3,3) << 1, 0, 0, 0, 0, 0, 0, 0, -1);
  cv::filter2D(m_in, m_out, -1 , kernel_emboss, cv::Point(-1, -1), 128, 4);

  // Fin chrono
  auto end = std::chrono::system_clock::now();
  auto elapsed = end - start;
  float elapsed_float = (float)elapsed.count();
  std::cout << elapsed_float/1000000 << endl;

  cv::imwrite("out_opti_full.jpg", m_out);

  return 0;
}
