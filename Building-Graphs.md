This is a description of building a description of an ngraph function using a C++ library. It is very easy to confuse C++ terms with their counterparts in the ngraph function and the C++ representations of those counterparts.

Graph building defines functions and values:
* _Primitive values_ are integers, floats, etc.
* A _value_ is either a tensor view of primitive values or a tuple of values. Primitive values are _not_ values. In a graph, values come from:
  * Literals,
  * _Calls_ to _ops_. When called with appropriate arguments, an _op_ produces a return value. All arguments not fixed at compile time must be values. We will use the term _parameter_ to refer to what stands in for an argument in an op definition, and _result_ for what stands in for the return value.
    * ngraph includes a number of pre-defined ops.
    * _functions_ are user-defined ops.
  * Parameters of user-defined _functions_.

The graph uses static typing:
* Primitive types: These are types such as fp32 and uint16, where the value is defined directly.
* Value types are defined recursively as tensor view types and tuple types, where
  * Tensor view types: These types describe indexed collections of primitive types. They are specified by a shape and an primitive type for the elements.
  * Tuple types: These are cartesian product types for tuples of tuples and tensors, described by a sequence of tuple types and tensor view types.

Every call must be able to determine the types of its arguments and the type of its result.

A user-defined function is _external_ if it can be called externally. An external function must specify a type for each of its parameters. It may also specify a type for its result.

Most built-in ops are like templated functions in C++ in that they can be used with a variety of argument types. If the types of each argument are known in a call, the op must be able to verify that the arguments are compatible, and it must be able to determine the type of the returned value. For example, the `add` op has two run-time parameters that must have the same value type, and will produce a result with the same value type as its parameters. The `tuple` op has zero or more run-time parameters of arbitrary value types and a result whose type is the tuple type of the types of the parameters.

Since external functions must have types for their parameters, we can determine the types of all calls that participate in computing the result of the external function.

During graph building, most of the storage associated with values is implicit. During compilation, explicit storage will be assigned in the form _value descriptors_; this storage will be referred to as the inputs and outputs of that calls.

`Function()` creates a user-defined function. We can set the result type and the parameter types. We must set the result to a value; a parameter, call, or literal.
* The `parameter(index)` method gets the specified parameter of the function.
* The `result(value)` method sets the return value of the function.

There are some special ops:

`Get(tuple, index)` accesses the specified value in the tuple. `index` must be in range for the tuple size, and the `tuple` must have tuple type; it cannot be a tensor.

    auto cluster_0 = Function::shared_ptr();
    cluster_0->result->type(element_type_float, Shape {32, 3});
    cluster_0->parameter(0)->type(element_type_float, Shape {7, 3});
    cluster_0->parameter(1)->type(element_type_float, Shape {3});
    cluster_0->parameter(2)->type(element_type_float, Shape {32, 7});
    cluster_0->parameter(3)->type(element_type_float, Shape {32, 7});
    auto arg3 = cluster_0->parameter(3);
    // call broadcast op on arg3, broadcasting on axis 1.
    auto broadcast_1 = op::broadcast(arg3, 1);
    auto arg2 = cluster_0->parameter(2);
    auto arg0 = cluster_0->parameter(0);
    // call dot op
    auto dot = op::dot(arg2, arg0);
    // Function returns tuple of dot and broadcast_1.
    cluster_0.result->value(op::tuple(dot, broadcast_1));

Since literals, ops, and parameters may all produce values in the graph, they all support the a graph traversal interface, `Node`:
`node.dependents` is a `const_iterator` for all nodes that a node depends on.
`node.op` returns an object that describes how the node executes. To be defined.