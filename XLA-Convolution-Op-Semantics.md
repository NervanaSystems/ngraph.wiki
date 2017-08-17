## References

1. `HloInstruction` have a [`ConvolutionDimensionNumbers`](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/xla/service/hlo_instruction.h#L981), used for tagging the input / filter / output  of the convolution op especially
2. Protobuf for [`ConvolutionDimensionNumbers`](https://github.com/tensorflow/tensorflow/blob/master/tensorflow/compiler/xla/xla_data.proto#L394)
3. [The `ToString` method](https://github.com/NervanaSystems/ngraph-tensorflow/blob/develop/tensorflow/compiler/xla/service/hlo_instruction.cc#L2391), shows how ```dim_labels=bf01_01io->bf01``` is generated

## Settings
```python
import tensorflow as tf
import numpy as np

batch = 8
in_height, in_width = 6, 6
filter_height, filter_width = 3, 3
in_channels, out_channels = 3, 4
```

## Experiment 1: NHWC
```python
x = tf.placeholder(tf.float32, shape=(batch, in_height, in_width, in_channels))
w = tf.placeholder(tf.float32, shape=(filter_height, filter_width, in_channels, out_channels))
f = tf.nn.conv2d(x, w, [1, 1, 1, 1], 'VALID')

with tf.Session() as sess:
    res = sess.run(f, feed_dict={x: np.ones((batch, in_height, in_width, in_channels)),
                                 w: np.ones((filter_height, filter_width, in_channels, out_channels))})
```
```
cluster_4[_XlaCompiledKernel=true,_XlaNumConstantArgs=0,_XlaNumResourceArgs=0].v5 (arg0: f32[8,6,6,3], arg1: f32[3,3,3,4]) -> f32[8,4,4,4] { 
  %arg0 = f32[8,6,6,3]{3,2,1,0} parameter(0)
  %arg1 = f32[3,3,3,4]{3,2,1,0} parameter(1)
  %convolution = f32[8,4,4,4]{3,2,1,0} convolution(f32[8,6,6,3]{3,2,1,0} %arg0, f32[3,3,3,4]{3,2,1,0} %arg1), window=3x3, dim_labels=b01f_01io->b01f # metadata=op_type: "Conv2D" op_name: "Conv2D_4"
  %tuple = (f32[8,4,4,4]{3,2,1,0}) tuple(f32[8,4,4,4]{3,2,1,0} %convolution)
  %get-tuple-element = f32[8,4,4,4]{3,2,1,0} get-tuple-element((f32[8,4,4,4]{3,2,1,0}) %tuple), index=0
}
```
notice the
```
dim_labels=b01f_01io->b01f
```

## Experiment 2: NCHW
```python
x = tf.placeholder(tf.float32, shape=(batch, in_channels, in_height, in_width))
w = tf.placeholder(tf.float32, shape=(filter_height, filter_width, in_channels, out_channels))
f = tf.nn.conv2d(x, w, [1, 1, 1, 1], 'VALID', data_format='NCHW')

with tf.Session() as sess:
    res = sess.run(f, feed_dict={x: np.ones((batch, in_channels, in_height, in_width)),
                                 w: np.ones((filter_height, filter_width, in_channels, out_channels))})
```
```
cluster_5[_XlaCompiledKernel=true,_XlaNumConstantArgs=0,_XlaNumResourceArgs=0].v5 (arg0: f32[8,3,6,6], arg1: f32[3,3,3,4]) -> f32[8,4,4,4] { 
  %arg0 = f32[8,3,6,6]{3,2,1,0} parameter(0)
  %arg1 = f32[3,3,3,4]{3,2,1,0} parameter(1)
  %convolution = f32[8,4,4,4]{3,2,1,0} convolution(f32[8,3,6,6]{3,2,1,0} %arg0, f32[3,3,3,4]{3,2,1,0} %arg1), window=3x3, dim_labels=bf01_01io->bf01 # metadata=op_type: "Conv2D" op_name: "Conv2D_5"
  %tuple = (f32[8,4,4,4]{3,2,1,0}) tuple(f32[8,4,4,4]{3,2,1,0} %convolution)
  %get-tuple-element = f32[8,4,4,4]{3,2,1,0} get-tuple-element((f32[8,4,4,4]{3,2,1,0}) %tuple), index=0
}
```
notice the
```dim_labels=bf01_01io->bf01```

## Conclusion
XLA Conv Op does has a parameter specifying the `input` / `filter` and `output` role ordering