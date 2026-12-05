CXX      ?= mpicxx
CXXFLAGS := -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude
TARGET   := heat3d_mpi
SRCS     := src/domain.cpp src/solver.cpp src/main.cpp
OBJS     := $(SRCS:.cpp=.o)

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

src/%.o: src/%.cpp include/heat3d.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TARGET)
