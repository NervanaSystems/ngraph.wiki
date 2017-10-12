Taking some notes here, I will formalize it as it grows.

### Installing ubuntu deps
A one-liner shortcuts.
```
sudo apt install bison flex libxml2-dev libxmlsec1-dev  python-dev cython python3-pip openmpi-bin libopenmpi-dev
```

### Where is my `make`
When calling
```
./build.sh something
```
a special `make` is used. It's located at
```
export NRV_MAKE=${NRV_SYSTEM_GIT_ROOT}/external/make/install/${NRV_MAKE_PLATFORM}/bin/make
```

### Python Argon Transformer relation
Here's python ngraph argon transformer: https://github.com/NervanaSystems/argon-transformer

It does  `from argon_sim import *` or `from argon_api import *`. Here, `argon_sim` and `argon_api` comes from the `system` repository, located under `system/argon/python/argon_sim` and `system/argon/python/argon_api`. The python path needs to be properly setup before use.

### Virtualenv and `PYTHONPATH`
The virutalenv does not contain the necessary library files (e.g. `.so`). The library files is available after built, and it's not automatically copied to python library path. That's why we need to manually add python path.

### Running C++ gtest unitest
After build, e.g.
```
./build.sh -j12
```
The unit test binary is available at `~/dev/system/_out/debug-x86_64-Linux/bin`:
```
➜  ~/dev/system/_out/debug-x86_64-Linux/bin (master) ✗ export NRV_DEVICE_LIBRARY_NAME=fsim2
➜  ~/dev/system/_out/debug-x86_64-Linux/bin (master) ✗ ./argon_test
Running main() from gtest_main.cc
[==========] Running 2 tests from 2 test cases.
[----------] Global test environment set-up.
[----------] 1 test from OpcodeHelperTest
[ RUN      ] OpcodeHelperTest.isMatrixMultOpTest
[       OK ] OpcodeHelperTest.isMatrixMultOpTest (0 ms)
[----------] 1 test from OpcodeHelperTest (0 ms total)

[----------] 1 test from SimpleEwTest
[ RUN      ] SimpleEwTest.GIVENtwoTensorsWHENewAdditionTHENvalidResult
[       OK ] SimpleEwTest.GIVENtwoTensorsWHENewAdditionTHENvalidResult (708 ms)
[----------] 1 test from SimpleEwTest (708 ms total)

[----------] Global test environment tear-down
[==========] 2 tests from 2 test cases ran. (709 ms total)
[  PASSED  ] 2 tests.
```
