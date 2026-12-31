CXX ?= c++
PYTHON ?= python3
ifeq ($(shell uname),Darwin)
    SDK := $(shell xcrun --show-sdk-path)
    CPPFLAGS += -isysroot $(SDK) -isystem $(SDK)/usr/include/c++/v1
endif

.PHONY: native test figures
native: build/schedule.so

build/schedule.so: grace_lm/schedule.cpp
	mkdir -p build
	$(CXX) $(CPPFLAGS) -std=c++17 -O3 -fPIC -shared $< -o $@

test: native
	$(PYTHON) -m pytest -q

figures:
	cd paper && $(PYTHON) charts.py
