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

It does  `from argon_sim import *` or `from argon_api import *`. Here, `argon_sim` and `argon_api` comes from the `system` repository, located under `system/argon/python/argon_sim` and `system/argon/python/argon_api`. The python path needs to be properly setup before use. We're not using these for ngraph-cpp.

### Virtualenv and `PYTHONPATH`
The virutalenv does not contain the necessary library files (e.g. `.so`). The library files is available after built, and it's not automatically copied to python library path. That's why we need to manually add python path.

### Running C++ gtest unitest
After build, e.g.
```
./build.sh -j12
```
Important: start the simulator first
```
$NRV_SYSTEM_GIT_ROOT/_out/debug-x86_64-Linux/bin/func_sim_2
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

### Shared libs
Output of ldd the gtest binary `argon_test`:
```linux-vdso.so.1   => (0x00007fff8e3ca000)
libargon_api.so   => /nfs/site/home/ylao/dev/system/_out/debug-x86_64-Linux/lib/libargon_api.so (0x00007f4e23682000)
libgtest.so       => /ec/fm/disks/nrv_algo_home01/ylao/dev/system/external/googletest/install/x86_64-Linux/lib/libgtest.so (0x00007f4e233d5000)
libgtest_main.so  => /ec/fm/disks/nrv_algo_home01/ylao/dev/system/external/googletest/install/x86_64-Linux/lib/libgtest_main.so (0x00007f4e231d4000)
libstdc++.so.6    => /usr/lib/x86_64-linux-gnu/libstdc++.so.6 (0x00007f4e22e52000)
libc.so.6         => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f4e22a88000)
liboptimizer.so   => /nfs/site/home/ylao/dev/system/_out/debug-x86_64-Linux/lib/liboptimizer.so (0x00007f4e2281f000)
libir_builder.so  => /nfs/site/home/ylao/dev/system/_out/debug-x86_64-Linux/lib/libir_builder.so (0x00007f4e225cc000)
libumd.so         => /nfs/site/home/ylao/dev/system/_out/debug-x86_64-Linux/lib/libumd.so (0x00007f4e2234b000)
libflex.so        => /nfs/site/home/ylao/dev/system/_out/debug-x86_64-Linux/lib/libflex.so (0x00007f4e22147000)
libmpi_cxx.so.1   => /usr/lib/libmpi_cxx.so.1 (0x00007f4e21f2c000)
libmpi.so.12      => /usr/lib/libmpi.so.12 (0x00007f4e21c56000)
libm.so.6         => /lib/x86_64-linux-gnu/libm.so.6 (0x00007f4e2194d000)
libgcc_s.so.1     => /lib/x86_64-linux-gnu/libgcc_s.so.1 (0x00007f4e21737000)
libpthread.so.0   => /lib/x86_64-linux-gnu/libpthread.so.0 (0x00007f4e2151a000)
libdisasm.so      => /ec/fm/disks/nrv_algo_home01/ylao/dev/system/_out/debug-x86_64-Linux/lib/libdisasm.so (0x00007f4e212dd000)
libdl.so.2        => /lib/x86_64-linux-gnu/libdl.so.2 (0x00007f4e210d9000)
libibverbs.so.1   => /usr/lib/libibverbs.so.1 (0x00007f4e20eca000)
libopen-rte.so.12 => /usr/lib/libopen-rte.so.12 (0x00007f4e20c50000)
libopen-pal.so.13 => /usr/lib/libopen-pal.so.13 (0x00007f4e209b3000)
libhwloc.so.5     => /usr/lib/x86_64-linux-gnu/libhwloc.so.5 (0x00007f4e20779000)
librt.so.1        => /lib/x86_64-linux-gnu/librt.so.1 (0x00007f4e20571000)
libutil.so.1      => /lib/x86_64-linux-gnu/libutil.so.1 (0x00007f4e2036e000)
libnuma.so.1      => /usr/lib/x86_64-linux-gnu/libnuma.so.1 (0x00007f4e20163000)
libltdl.so.7      => /usr/lib/x86_64-linux-gnu/libltdl.so.7 (0x00007f4e1ff59000)
/lib64/ld-linux-x86-64.so.2 (0x00007f4e23bfb000)
```

### After the setup guide, these might be helpful
Set these **env vars** always
```
export NRV_DEVICE_LIBRARY_NAME=fsim2
export NRV_DMAHOST_PORT=50000
```
Start simulator (required for python funcsim tests and c++ gtests)
```
$NRV_SYSTEM_GIT_ROOT/_out/debug-x86_64-Linux/bin/func_sim_2
```

#### open another terminal and set the above env vars to run the tests 
  
Run python tests
```
cd $NRV_SYSTEM_GIT_ROOT/tests/uapi/1chip/l0
python -m pytest test_dma_basic.py
```
Run c++ tests
```
cd $NRV_SYSTEM_GIT_ROOT/_out/debug-x86_64-Linux/bin
./argon_test
```

### Compiler flags
```
g++ -std=c++11
    -I/home/yixing/dev/system/tests/argon/gtest/../../../argon/export
    -I/home/yixing/dev/system/tests/argon/gtest/../../../argon/src
    -I/home/yixing/dev/system/_out/debug-x86_64-Linux/include
    -I/home/yixing/dev/system/external/googletest/install/x86_64-Linux/include
    -D_GLIBCXX_USE_CXX11_ABI=0 -DDEBUG_BUILD -fno-exceptions
    -Werror -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers  -Wno-packed-bitfield-compat
    -fPIC -O0 -g -ggdb
    -MD -MT /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/built/opcode_helper.o
    -MP -MF /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/depend/opcode_helper.d
     -c -o /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/built/opcode_helper.o
     /home/yixing/dev/system/tests/argon/gtest/opcode_helper.cpp
g++ -std=c++11 -I/home/yixing/dev/system/tests/argon/gtest/../../../argon/export
    -I/home/yixing/dev/system/tests/argon/gtest/../../../argon/src
    -I/home/yixing/dev/system/_out/debug-x86_64-Linux/include
    -I/home/yixing/dev/system/external/googletest/install/x86_64-Linux/include
    -D_GLIBCXX_USE_CXX11_ABI=0 -DDEBUG_BUILD -fno-exceptions
    -Werror -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
     -Wno-packed-bitfield-compat -fPIC -O0 -g -ggdb
     -MD -MT /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/built/simple_ew.o
     -MP -MF /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/depend/simple_ew.d
     -c -o /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/built/simple_ew.o
     /home/yixing/dev/system/tests/argon/gtest/simple_ew.cpp
g++ -std=c++11
    -o /home/yixing/dev/system/_out/debug-x86_64-Linux/bin/argon_test
    -fno-exceptions -Werror -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -Wno-packed-bitfield-compat
    -fPIC -O0 -g -ggdb
    -Wl,-rpath,/home/yixing/dev/system/external/googletest/install/x86_64-Linux/lib
    /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/built/opcode_helper.o
    /home/yixing/dev/system/_out/debug-x86_64-Linux/built/tests/argon/gtest/built/simple_ew.o
    -Wl,-rpath,/home/yixing/dev/system/_out/debug-x86_64-Linux/lib
    -L/home/yixing/dev/system/_out/debug-x86_64-Linux/lib
    -largon_api `mpic++ --showme:link`
    -L/home/yixing/dev/system/external/googletest/install/x86_64-Linux/lib -lgtest -lgtest_main
```