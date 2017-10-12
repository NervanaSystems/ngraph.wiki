Taking some notes here, I will formalize it as it grows.

### Installing ubuntu deps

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

### How python installs

That's strange, why do we need to manually set `PYTHONPATH`?

### 