This is a description of building a description of an ngraph function using a C++ library. It is very easy to confuse C++ terms with their counterparts in the ngraph function and the C++ representations of those counterparts.

# Graph Basics

## Descriptions of ngraph values
* _Element values_ are integers, floats, etc.
  * Each type of element value is described by an `ElementType`.
  * A C++ type is required for referencing literals during compilation.
  * The value may be represented differently in a compiled compilation. For example, a 32-bit float can hold a 16-bit float.
* A _value_ in a graph is either a tensor view or a tuple.
  * A tensor view is an indexed collection of element values, all of the same element type. An element value is not a graph value, but a 0-rank tensor holds one element value and serves the same purpose.
  * A tuple is 0 or more values, which can consist of tuples and tensor views.
* Analogous to the value are value types, also defined recursively.
  * Tensor view types: These types describe indexed collections of primitive types. They are specified by a shape and an primitive type for the elements.
  * Tuple types: These are cartesian product types for tuples of tuples and tensors, described by a sequence of tuple types and tensor view types.

During graph building, most of the storage associated with values is implicit. During compilation, explicit storage will be assigned in the form _value descriptors_; this storage will be referred to as the inputs and outputs of that calls.

## Sources of values
The graph is strongly typed. Every source of a value in the graph must be associated with a type.
In a graph, values come from:
  * Literals.
    * A value type is associated with each literal, and must be consistent with the literal's value.
  * _Calls_ to _ops_. When called with appropriate arguments, an _op_ produces a return value. All arguments not fixed at compile time must be values. We will use the term _parameter_ to refer to what stands in for an argument in an op definition, and _result_ for what stands in for the returned value.
    * ngraph includes a number of built-in ops.
      * Built-in ops are like templated functions in C++ in that they can be used with a variety of argument types. If the types of each argument are known in a call, the op must be able to verify that the arguments are compatible, and it must be able to determine the type of the returned value. For example, the `add` op has two run-time parameters that must have the same value type, and will produce a result with the same value type as its parameters. The `tuple` op has zero or more run-time parameters of arbitrary value types and a result whose type is the tuple type of the types of the parameters.
    * _functions_ are user-defined ops.
      * A user-defined function is _external_ if it can be called externally. An external function must specify a type for each of its parameters. It may also specify a type for its result.
      * The result is a graph node that depends only on parameters.
      * The result type of a call to a function is determined from the types of the arguments.
  * Parameters of user-defined _functions_.
    * Externally callable functions must specify a type for each parameter.

# Building a Graph

The graph is composed of instances of the class `Node`. Nodes are created by helpers described below.
* method `dependents()` is a vector of nodes that must be computed before the result of `Node` can be used.

## User-defined functions

`make_shared<Function>()` creates a user-defined function.
* method `parameter(index)` gets the specified parameter of the function.
  * method `type()` returns the type.
  * method `type(ValueType t)` sets the type to t.
  * method `type(ElementType element_type, Shape shape)` sets the type to a `TensorViewType`. 
* method `result()` gets the function's result.
  * method `value()` returns the node providing the value.
  * method `value(Node node)` sets the node that will provide the value.
  * Type methods are available as with parameters.
* A user function is callable, and can be used to add a call to it in the graph.

## Built-in Ops

Calls to built-in ops are created with helper functions generally in the `op` namespace. Ops are generally callable singletons that build calls.

`op::tuple()` produces an empty tuple. The overload `Tuple(list<Value>)` adds a value to the tuple.
* method `push_back(value)` adds a value to the tuple operation.
* method `get(index)` is a call that returns the specified component. `index` is a compile-time value.

## Example

    // Function with 4 parameters
    auto cluster_0 = make_shared<Function>(4);
    cluster_0->result()->type(element_type_float, Shape {32, 3});
    cluster_0->parameter(0)->type(element_type_float, Shape {Shape {7, 3}});
    cluster_0->parameter(1)->type(element_type_float, Shape {Shape {3}});
    cluster_0->parameter(2)->type(element_type_float, Shape {Shape {32, 7}});
    cluster_0->parameter(3)->type(element_type_float, Shape {Shape {32, 7}});
    auto arg3 = cluster_0->parameter(3);
    // call broadcast op on arg3, broadcasting on axis 1.
    auto broadcast_1 = op::broadcast(arg3, 1);
    auto arg2 = cluster_0->parameter(2);
    auto arg0 = cluster_0->parameter(0);
    // call dot op
    auto dot = op::dot(arg2, arg0);
    // Function returns tuple of dot and broadcast_1.
    cluster_0->result()->value(dot);

# Defining built-in ops

This section is very preliminary.

Built-in ops are used for several purposes:
* Constructing call nodes in the graph.
  * Checking type-consistency of arguments
  * Specifying the result type for a call
* Indicating preliminary tensor needs
  * Index operations are aliased views
  * Tuples are unboxed into tensor views
  * Remaining ops given vectors of inputs and outputs 
* Constructing patterns that will match sub-graphs
* Pre-transformer code generation
* Debug streaming of call descriptions

The general `Node` class provides for dependents and node type. The class `Call` subclasses `Node`. Built-in op implementations can subclass `Call` to provide storage for compile-time parameters, such as broadcast indices.

The plan is that the abstract class `Op` will have methods to be implemented by built-in ops. Each built-in op corresponds to a callable singleton (in the `ngraph::op` namespace) that constructs the appropriate `Call`. As a singleton, the op can conveniently be used as a constant in patterns. Call objects will be able to find their related op.

