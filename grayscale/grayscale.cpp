#include <opencv2/opencv.hpp>

#include <vector>
#include <chrono>

int main()
{
  cv::Mat m_in = cv::imread("../in.jpg", cv::IMREAD_UNCHANGED );
  auto rgb = m_in.data;
  
  std::vector< unsigned char > g( m_in.rows * m_in.cols );
  cv::Mat m_out( m_in.rows, m_in.cols, CV_8UC1, g.data() );

  for(int y = 0; y < m_in.rows; y++)
    {

        for(int x = 0; x < m_in.cols; x++)
        {
            uchar R = m_in.at<cv::Vec3b>(y,x)[0];
            uchar G = m_in.at<cv::Vec3b>(y,x)[1];
            uchar B = m_in.at<cv::Vec3b>(y,x)[2];

            m_out.at<uchar>(y,x) = (307*R + 604*G + 113*B)/1024;
        }
    }

  
  cv::imwrite( "out2.jpg", m_out );
  
  return 0;
}
