CXX=g++
CXXFLAGS=-O3 -march=native -I/usr/include/opencv4/
NVFLAGS=-O3 -I/usr/include/opencv4/ -ccbin g++-10
LDLIBS=`pkg-config --libs opencv4`

main: main.cpp
	$(CXX) $(CXXFLAGS) -o out $< $(LDLIBS)

main-cu: main.cu
	nvcc $(NVFLAGS) -o out-cu $< $(LDLIBS)
	
all: main main-cu

.PHONY: clean

clean:
	rm out out-cu