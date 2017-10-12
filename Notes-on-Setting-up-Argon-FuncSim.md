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

### How python installs at `make`

TODO.

### Python Argon Transformer relation
Here's python ngraph argon transformer: https://github.com/NervanaSystems/argon-transformer

It does  `from argon_sim import *` or `from argon_api import *`. Here, `argon_sim` and `argon_api` comes from the `system` repository, located under `system/argon/python/argon_sim` and `system/argon/python/argon_api`. The python path needs to be properly setup before use.

Q: how does python ngraph argon transformer deal with virtualenv? Using the same virtualenv builder?

### Fundamental question

Get a standalone C++ argon api unit test working. Does it need a server?
