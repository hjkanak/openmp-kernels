CXX      ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -fopenmp -Iinclude

SRCS := $(wildcard src/*.cpp)
BINS := $(patsubst src/%.cpp,build/%,$(SRCS))

.PHONY: all clean bench

all: $(BINS)

build/%: src/%.cpp include/common.hpp | build
	$(CXX) $(CXXFLAGS) $< -o $@

build:
	mkdir -p build

bench: all
	mkdir -p results
	for b in $(BINS); do echo "== $$b"; ./$$b | tee results/$$(basename $$b).txt; done

clean:
	rm -rf build
