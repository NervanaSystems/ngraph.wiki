## 0. Setups
- Checkout and build this branch: https://github.com/NervanaSystems/ngraph-tensorflow/tree/yixing/cpu-dump
- Currently, use `XLA_CPU` since `XLA_NGRAPH` is not completed and would cause exceptions
- Changes:
  - Raised `XLA_CPU`'s priority
  - Disabled optimizations (otherwise we'll get fusion ops)
  - Dump computations, and nested computations

## 1. Simple examples
### 1.1 Add
```python
import tensorflow as tf
import numpy as np

a = tf.placeholder(tf.float32, shape=(2, 3))
b = tf.placeholder(tf.float32, shape=(2, 3))
f = a + b

with tf.Session() as sess:
    res = sess.run(f, feed_dict={a: np.ones((2, 3)),
                                 b: np.ones((2, 3))})
    print(res)
```
```
[CpuCompiler::Compile]
# Entry Computation
cluster_0[_XlaCompiledKernel=true,_XlaNumConstantArgs=0,_XlaNumResourceArgs=0].v5 (arg0: f32[2,3], arg1: f32[2,3]) -> f32[2,3] { 
  %arg0 = f32[2,3]{1,0} parameter(0)
  %arg1 = f32[2,3]{1,0} parameter(1)
  %add = f32[2,3]{1,0} add(f32[2,3]{1,0} %arg0, f32[2,3]{1,0} %arg1) # metadata=op_type: "Add" op_name: "add"
  %tuple = (f32[2,3]{1,0}) tuple(f32[2,3]{1,0} %add)
  %get-tuple-element = f32[2,3]{1,0} get-tuple-element((f32[2,3]{1,0}) %tuple), index=0
}
# Embeded Computations
Number of Embedded Computations: 0
```
### 1.2 Embedded Computations: `sum <-> reduce(add, tensor)`
```python
import tensorflow as tf
import numpy as np

a = tf.placeholder(tf.float32, shape=(2, 3))
f = tf.reduce_sum(a, axis=1)

with tf.Session() as sess:
    res = sess.run(f, feed_dict={a: np.ones((2, 3))})
    print(res)
```
```
[CpuCompiler::Compile]
# Entry Computation
cluster_0[_XlaCompiledKernel=true,_XlaNumConstantArgs=0,_XlaNumResourceArgs=0].v6 (arg0: f32[2,3]) -> f32[2] { 
  %arg0 = f32[2,3]{1,0} parameter(0)
  %constant = f32[] constant(0) # metadata=op_type: "Sum" op_name: "Sum"
  %reduce = f32[2]{0} reduce(f32[2,3]{1,0} %arg0, f32[] %constant), dimensions={1}, calls=Sum-reduction.v3 # metadata=op_type: "Sum" op_name: "Sum"
  %tuple = (f32[2]{0}) tuple(f32[2]{0} %reduce)
  %get-tuple-element = f32[2]{0} get-tuple-element((f32[2]{0}) %tuple), index=0
  %constant.1 = s32[] constant(1) # metadata=op_type: "Const" op_name: "Sum/reduction_indices"
}
# Embeded Computations
Number of Embedded Computations: 1
Sum-reduction.v3 (x: f32[], y: f32[]) -> f32[] { 
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  %add = f32[] add(f32[] %x, f32[] %y)
}
```

## 2. MNIST MLP
Below is the detailed dump for MNIST MLP, using unmodified https://github.com/NervanaSystems/ngraph-tensorflow/blob/develop/tensorflow/examples/tutorials/mnist/mnist_softmax_xla.py
```
[CpuCompiler::Compile]
# Entry Computation
cluster_2[_XlaCompiledKernel=true,_XlaNumConstantArgs=1,_XlaNumResourceArgs=0].v18 () -> s32[2] { 
  %constant.1 = s32[1]{0} constant({-1}) # metadata=op_type: "Const" op_name: "concat_1/values_0"
  %constant = s32[2]{0} constant({100, 10}) # metadata=op_type: "Shape" op_name: "gradients/Reshape_grad/Shape"
  %slice = s32[1]{0} slice(s32[2]{0} %constant), slice={[1:2]} # metadata=op_type: "Slice" op_name: "Slice"
  %concatenate = s32[2]{0} concatenate(s32[1]{0} %constant.1, s32[1]{0} %slice), dimensions={0} # metadata=op_type: "ConcatV2" op_name: "concat"
}
# Embeded Computations
Number of Embedded Computations: 0
[CpuCompiler::Compile]
# Entry Computation
cluster_2[_XlaCompiledKernel=true,_XlaNumConstantArgs=1,_XlaNumResourceArgs=0].v25 () -> s32[2] { 
  %constant.1 = s32[1]{0} constant({-1}) # metadata=op_type: "Const" op_name: "concat_1/values_0"
  %constant = s32[2]{0} constant({100, 10}) # metadata=op_type: "_Arg" op_name: "shape_2_0_arg"
  %slice = s32[1]{0} slice(s32[2]{0} %constant), slice={[1:2]} # metadata=op_type: "Slice" op_name: "Slice_1"
  %concatenate = s32[2]{0} concatenate(s32[1]{0} %constant.1, s32[1]{0} %slice), dimensions={0} # metadata=op_type: "ConcatV2" op_name: "concat_1"
}
# Embeded Computations
Number of Embedded Computations: 0
[CpuCompiler::Compile]
# Entry Computation
cluster_2[_XlaCompiledKernel=true,_XlaNumConstantArgs=1,_XlaNumResourceArgs=0].v16 () -> s32[1] { 
  %constant = s32[2]{0} constant({100, 10}) # metadata=op_type: "Shape" op_name: "gradients/Reshape_grad/Shape"
  %slice = s32[1]{0} slice(s32[2]{0} %constant), slice={[0:1]} # metadata=op_type: "Slice" op_name: "Slice_2"
}
# Embeded Computations
Number of Embedded Computations: 0
[CpuCompiler::Compile]
# Entry Computation
cluster_2[_XlaCompiledKernel=true,_XlaNumConstantArgs=1,_XlaNumResourceArgs=0].v82 (arg0: f32[784,10], arg1: f32[10], arg2: f32[100,784], arg3: f32[100,10]) -
> (f32[10], f32[784,10]) { 
  %constant = f32[] constant(0) # metadata=op_type: "Tile" op_name: "gradients/Mean_grad/Tile"
  %broadcast = f32[100]{0} broadcast(f32[] %constant), dimensions={} # metadata=op_type: "Tile" op_name: "gradients/Mean_grad/Tile"
  %constant.1 = f32[1]{0} constant({1}) # metadata=op_type: "Const" op_name: "gradients/Mean_grad/Reshape/_4__cf__4"
  %add.2 = f32[100]{0} add(f32[100]{0} %broadcast, f32[1]{0} %constant.1) # metadata=op_type: "Tile" op_name: "gradients/Mean_grad/Tile"
  %constant.3 = s32[1]{0} constant({100}) # metadata=op_type: "Shape" op_name: "gradients/Mean_grad/Shape_1"
  %constant.2 = s32[] constant(1) # metadata=op_type: "Prod" op_name: "gradients/Mean_grad/Prod"
  %reduce = s32[] reduce(s32[1]{0} %constant.3, s32[] %constant.2), dimensions={0}, calls=gradients/Mean_grad/Prod-reduction.v3 # metadata=op_type: "Prod" op_
name: "gradients/Mean_grad/Prod"
  %reshape = s32[1]{0} reshape(s32[] %reduce) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %broadcast.1 = s32[1,1]{1,0} broadcast(s32[1]{0} %reshape), dimensions={1} # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %reshape.1 = s32[] reshape(s32[1,1]{1,0} %broadcast.1) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %constant.6 = s32[] constant(0) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %less-than = pred[] less-than(s32[] %reshape.1, s32[] %constant.6) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %constant.4 = s32[] constant(1) # metadata=op_type: "Const" op_name: "gradients/Mean_grad/Maximum/_2__cf__2"
  %reshape.2 = s32[1]{0} reshape(s32[] %constant.4) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %broadcast.2 = s32[1,1]{1,0} broadcast(s32[1]{0} %reshape.2), dimensions={1} # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %reshape.3 = s32[] reshape(s32[1,1]{1,0} %broadcast.2) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %less-than.1 = pred[] less-than(s32[] %reshape.3, s32[] %constant.6) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %not-equal-to = pred[] not-equal-to(pred[] %less-than, pred[] %less-than.1) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %abs = s32[] abs(s32[] %reshape.1) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %abs.1 = s32[] abs(s32[] %reshape.3) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %add.3 = s32[] add(s32[] %abs, s32[] %abs.1) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %constant.5 = s32[] constant(1) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %subtract = s32[] subtract(s32[] %add.3, s32[] %constant.5) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %negate = s32[] negate(s32[] %subtract) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %divide.1 = s32[] divide(s32[] %negate, s32[] %abs.1) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %divide = s32[] divide(s32[] %reshape.1, s32[] %reshape.3) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %select = s32[] select(pred[] %not-equal-to, s32[] %divide.1, s32[] %divide) # metadata=op_type: "FloorDiv" op_name: "gradients/Mean_grad/floordiv"
  %convert = f32[] convert(s32[] %select) # metadata=op_type: "Cast" op_name: "gradients/Mean_grad/Cast"
  %divide.2 = f32[100]{0} divide(f32[100]{0} %add.2, f32[] %convert) # metadata=op_type: "RealDiv" op_name: "gradients/Mean_grad/truediv"
  %reshape.4 = f32[100]{0} reshape(f32[100]{0} %divide.2) # metadata=op_type: "Reshape" op_name: "gradients/Reshape_2_grad/Reshape"
  %reshape.5 = f32[100,1]{1,0} reshape(f32[100]{0} %reshape.4) # metadata=op_type: "ExpandDims" op_name: "gradients/SoftmaxCrossEntropyWithLogits_grad/ExpandDims"
  %arg2 = f32[100,784]{1,0} parameter(2)
  %arg0 = f32[784,10]{1,0} parameter(0)
  %dot = f32[100,10]{1,0} dot(f32[100,784]{1,0} %arg2, f32[784,10]{1,0} %arg0) # metadata=op_type: "MatMul" op_name: "MatMul"
  %arg1 = f32[10]{0} parameter(1)
  %broadcast.3 = f32[100,10]{1,0} broadcast(f32[10]{0} %arg1), dimensions={1} # metadata=op_type: "Add" op_name: "add"
  %add.4 = f32[100,10]{1,0} add(f32[100,10]{1,0} %dot, f32[100,10]{1,0} %broadcast.3) # metadata=op_type: "Add" op_name: "add"
  %reshape.6 = f32[100,10]{1,0} reshape(f32[100,10]{1,0} %add.4) # metadata=op_type: "Reshape" op_name: "Reshape"
  %constant.7 = f32[] constant(-inf) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %reduce.1 = f32[100]{0} reduce(f32[100,10]{1,0} %reshape.6, f32[] %constant.7), dimensions={1}, calls=max<float>.v3 # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %broadcast.4 = f32[100,10]{1,0} broadcast(f32[100]{0} %reduce.1), dimensions={0} # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %subtract.1 = f32[100,10]{1,0} subtract(f32[100,10]{1,0} %reshape.6, f32[100,10]{1,0} %broadcast.4) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %exponential = f32[100,10]{1,0} exponential(f32[100,10]{1,0} %subtract.1) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %constant.8 = f32[] constant(0) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %reduce.2 = f32[100]{0} reduce(f32[100,10]{1,0} %exponential, f32[] %constant.8), dimensions={1}, calls=add<float>.v3 # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %broadcast.5 = f32[100,10]{1,0} broadcast(f32[100]{0} %reduce.2), dimensions={0} # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %divide.3 = f32[100,10]{1,0} divide(f32[100,10]{1,0} %exponential, f32[100,10]{1,0} %broadcast.5) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %arg3 = f32[100,10]{1,0} parameter(3)
  %reshape.7 = f32[100,10]{1,0} reshape(f32[100,10]{1,0} %arg3) # metadata=op_type: "Reshape" op_name: "Reshape_1"
  %subtract.2 = f32[100,10]{1,0} subtract(f32[100,10]{1,0} %divide.3, f32[100,10]{1,0} %reshape.7) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %multiply.1 = f32[100,10]{1,0} multiply(f32[100,1]{1,0} %reshape.5, f32[100,10]{1,0} %subtract.2) # metadata=op_type: "Mul" op_name: "gradients/SoftmaxCrossEntropyWithLogits_grad/mul"
  %reshape.8 = f32[100,10]{1,0} reshape(f32[100,10]{1,0} %multiply.1) # metadata=op_type: "Reshape" op_name: "gradients/Reshape_grad/Reshape"
  %constant.9 = f32[] constant(0) # metadata=op_type: "Sum" op_name: "gradients/add_grad/Sum_1"
  %reduce.3 = f32[10]{0} reduce(f32[100,10]{1,0} %reshape.8, f32[] %constant.9), dimensions={0}, calls=gradients/add_grad/Sum_1-reduction.v3 # metadata=op_type: "Sum" op_name: "gradients/add_grad/Sum_1"
  %reshape.10 = f32[10]{0} reshape(f32[10]{0} %reduce.3) # metadata=op_type: "Reshape" op_name: "gradients/add_grad/Reshape_1"
  %transpose = f32[784,100]{0,1} transpose(f32[100,784]{1,0} %arg2), dimensions={1,0} # metadata=op_type: "MatMul" op_name: "gradients/MatMul_grad/MatMul_1"
  %reshape.9 = f32[100,10]{1,0} reshape(f32[100,10]{1,0} %reshape.8) # metadata=op_type: "Reshape" op_name: "gradients/add_grad/Reshape"
  %dot.1 = f32[784,10]{1,0} dot(f32[784,100]{0,1} %transpose, f32[100,10]{1,0} %reshape.9) # metadata=op_type: "MatMul" op_name: "gradients/MatMul_grad/MatMul_1"
  %tuple = (f32[10]{0}, f32[784,10]{1,0}) tuple(f32[10]{0} %reshape.10, f32[784,10]{1,0} %dot.1)
  %constant.10 = s32[1]{0} constant({1}) # metadata=op_type: "Const" op_name: "Slice_1/begin/_0__cf__0"
  %constant.12 = s32[] constant(0) # metadata=op_type: "Const" op_name: "concat_1/axis"
  %constant.13 = s32[1]{0} constant({0}) # metadata=op_type: "Const" op_name: "gradients/Mean_grad/Const"
  %constant.14 = s32[] constant(-1) # metadata=op_type: "Const" op_name: "gradients/SoftmaxCrossEntropyWithLogits_grad/ExpandDims/dim"
  %constant.15 = s32[1]{0} constant({10}) # metadata=op_type: "Const" op_name: "gradients/add_grad/Shape_1"
  %constant.16 = s32[2]{0} constant({100, 10}) # metadata=op_type: "Shape" op_name: "gradients/Reshape_grad/Shape"
  %slice = s32[1]{0} slice(s32[2]{0} %constant.16), slice={[0:1]} # metadata=op_type: "Slice" op_name: "Slice_2"
  %constant.11 = s32[1]{0} constant({-1}) # metadata=op_type: "Const" op_name: "concat_1/values_0"
  %slice.1 = s32[1]{0} slice(s32[2]{0} %constant.16), slice={[1:2]} # metadata=op_type: "Slice" op_name: "Slice"
  %concatenate = s32[2]{0} concatenate(s32[1]{0} %constant.11, s32[1]{0} %slice.1), dimensions={0} # metadata=op_type: "ConcatV2" op_name: "concat"
  %constant.17 = s32[2]{0} constant({100, 10}) # metadata=op_type: "Shape" op_name: "gradients/add_grad/Shape"
  %constant.18 = s32[0]{0} constant({}) # metadata=op_type: "BroadcastGradientArgs" op_name: "gradients/add_grad/BroadcastGradientArgs"
  %constant.19 = s32[1]{0} constant({0}) # metadata=op_type: "BroadcastGradientArgs" op_name: "gradients/add_grad/BroadcastGradientArgs"
  %constant.20 = s32[2]{0} constant({100, 10}) # metadata=op_type: "_Arg" op_name: "shape_2_0_arg"
  %slice.2 = s32[1]{0} slice(s32[2]{0} %constant.20), slice={[1:2]} # metadata=op_type: "Slice" op_name: "Slice_1"
  %concatenate.1 = s32[2]{0} concatenate(s32[1]{0} %constant.11, s32[1]{0} %slice.2), dimensions={0} # metadata=op_type: "ConcatV2" op_name: "concat_1"
  %negate.1 = f32[100,10]{1,0} negate(f32[100,10]{1,0} %reshape.7) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %log = f32[100]{0} log(f32[100]{0} %reduce.2) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %broadcast.6 = f32[100,10]{1,0} broadcast(f32[100]{0} %log), dimensions={0} # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %subtract.3 = f32[100,10]{1,0} subtract(f32[100,10]{1,0} %subtract.1, f32[100,10]{1,0} %broadcast.6) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %multiply.2 = f32[100,10]{1,0} multiply(f32[100,10]{1,0} %negate.1, f32[100,10]{1,0} %subtract.3) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %constant.21 = f32[] constant(0) # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %reduce.4 = f32[100]{0} reduce(f32[100,10]{1,0} %multiply.2, f32[] %constant.21), dimensions={1}, calls=add<float>.v3 # metadata=op_type: "SoftmaxCrossEntropyWithLogits" op_name: "SoftmaxCrossEntropyWithLogits"
  %reshape.11 = f32[100]{0} reshape(f32[100]{0} %reduce.4) # metadata=op_type: "Reshape" op_name: "Reshape_2"
  %constant.22 = s32[1]{0} constant({100}) # metadata=op_type: "Shape" op_name: "gradients/Reshape_2_grad/Shape"
  %transpose.1 = f32[10,784]{0,1} transpose(f32[784,10]{1,0} %arg0), dimensions={1,0} # metadata=op_type: "MatMul" op_name: "gradients/MatMul_grad/MatMul"
  %dot.2 = f32[100,784]{1,0} dot(f32[100,10]{1,0} %reshape.9, f32[10,784]{0,1} %transpose.1) # metadata=op_type: "MatMul" op_name: "gradients/MatMul_grad/MatMul"
}
# Embeded Computations
Number of Embedded Computations: 4
gradients/Mean_grad/Prod-reduction.v3 (x: s32[], y: s32[]) -> s32[] { 
  %x.3 = s32[] parameter(0)
  %y.3 = s32[] parameter(1)
  %multiply = s32[] multiply(s32[] %x.3, s32[] %y.3)
}
max<float>.v3 (x: f32[], y: f32[]) -> f32[] { 
  %x.1 = f32[] parameter(0)
  %y.1 = f32[] parameter(1)
  %maximum = f32[] maximum(f32[] %x.1, f32[] %y.1)
}
add<float>.v3 (x: f32[], y: f32[]) -> f32[] { 
  %x.2 = f32[] parameter(0)
  %y.2 = f32[] parameter(1)
  %add.1 = f32[] add(f32[] %x.2, f32[] %y.2)
}
gradients/add_grad/Sum_1-reduction.v3 (x: f32[], y: f32[]) -> f32[] { 
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  %add = f32[] add(f32[] %x, f32[] %y)
}
[CpuCompiler::Compile]
# Entry Computation
cluster_5[_XlaCompiledKernel=true,_XlaNumConstantArgs=0,_XlaNumResourceArgs=0].v7 (arg0: f32[784,10], arg1: f32[10], arg2: f32[10000,784]) -> f32[10000,10] { 
  %arg2 = f32[10000,784]{1,0} parameter(2)
  %arg0 = f32[784,10]{1,0} parameter(0)
  %dot = f32[10000,10]{1,0} dot(f32[10000,784]{1,0} %arg2, f32[784,10]{1,0} %arg0) # metadata=op_type: "MatMul" op_name: "MatMul"
  %arg1 = f32[10]{0} parameter(1)
  %broadcast = f32[10000,10]{1,0} broadcast(f32[10]{0} %arg1), dimensions={1} # metadata=op_type: "Add" op_name: "add"
  %add = f32[10000,10]{1,0} add(f32[10000,10]{1,0} %dot, f32[10000,10]{1,0} %broadcast) # metadata=op_type: "Add" op_name: "add"
  %tuple = (f32[10000,10]{1,0}) tuple(f32[10000,10]{1,0} %add)
  %get-tuple-element = f32[10000,10]{1,0} get-tuple-element((f32[10000,10]{1,0}) %tuple), index=0
}
# Embeded Computations
Number of Embedded Computations: 0
[CpuCompiler::Compile]
# Entry Computation
cluster_4[_XlaCompiledKernel=true,_XlaNumConstantArgs=0,_XlaNumResourceArgs=0].v11 (arg0: s64[10000], arg1: s64[10000]) -> f32[] { 
  %arg0 = s64[10000]{0} parameter(0)
  %arg1 = s64[10000]{0} parameter(1)
  %equal-to = pred[10000]{0} equal-to(s64[10000]{0} %arg0, s64[10000]{0} %arg1) # metadata=op_type: "Equal" op_name: "Equal"
  %convert = f32[10000]{0} convert(pred[10000]{0} %equal-to) # metadata=op_type: "Cast" op_name: "Cast_1"
  %constant = f32[] constant(0) # metadata=op_type: "Mean" op_name: "Mean_1"
  %reduce = f32[] reduce(f32[10000]{0} %convert, f32[] %constant), dimensions={0}, calls=Mean_1-reduction.v3 # metadata=op_type: "Mean" op_name: "Mean_1"
  %constant.1 = f32[] constant(10000) # metadata=op_type: "Mean" op_name: "Mean_1"
  %divide = f32[] divide(f32[] %reduce, f32[] %constant.1) # metadata=op_type: "Mean" op_name: "Mean_1"
  %tuple = (f32[]) tuple(f32[] %divide)
  %get-tuple-element = f32[] get-tuple-element((f32[]) %tuple), index=0
  %constant.2 = s32[1]{0} constant({0}) # metadata=op_type: "Const" op_name: "Const_1"
}
# Embeded Computations
Number of Embedded Computations: 1
Mean_1-reduction.v3 (x: f32[], y: f32[]) -> f32[] { 
  %x = f32[] parameter(0)
  %y = f32[] parameter(1)
  %add = f32[] add(f32[] %x, f32[] %y)
}
```