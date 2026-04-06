CXX=g++
CXXFLAGS=-O3 -march=native -I/usr/include/opencv4/
NVFLAGS=-O3 -I/usr/include/opencv4/ -ccbin g++
LDLIBS=`pkg-config --libs opencv4`

main: main.cpp
	$(CXX) $(CXXFLAGS) -o out $< $(LDLIBS)

main-opti: main-opti.cpp
	nvcc $(NVFLAGS) -o out-opti $< $(LDLIBS)

main-opti-full: main-opti-full.cpp
	nvcc $(NVFLAGS) -o out-opti-full $< $(LDLIBS)

main-cu: main.cu
	nvcc $(NVFLAGS) -o out-cu $< $(LDLIBS)

main-cu-opti: main-opti.cu
	nvcc $(NVFLAGS) -o out-cu-opti $< $(LDLIBS)

all: main main-cu main-opti main-opti-full main-cu-opti

.PHONY: clean

clean:
	rm out out-cu