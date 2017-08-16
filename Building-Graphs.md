An ngraph values can be:
* a tensor view,
* a tuple of 0 or more ngraph values.

A ValueType describes the type of a value:
* TensorViewType(element_type, sequence<size_t>)
* TupleType(sequence<ValueType>)

A ValueDecl describes a Value. At a minimum, it includes the ValueType and a sequence of zero or more InputDecls, where each InputDecl is connected to a ValueDecl. A ValueDecl may also be associated with a value.

Most (all?) ValueDecls are derived from the BaseOp class.

An op is constructed from an execution scope, a sequence of ValueDecls, and any additional parameters specific to the kind of op. The execution scope is the function being defined (see below). Each ValueDecl is associated with its respective InputDecl. The types of the inputs must be consistent for the op (for example, the inputs of a BinaryElementwiseOp must have the same type) and are used to compute the ValueType for the output. All ValueDecls must be in scope, as determined by the scope.

There are some special ops:

GetOp(scope, {tuple}, index) accesses the specified value in the tuple.

FunctionOp(scope, sequence<ValueType> ValueType) creates a function, which is defined by a sub-graph. The global execution scope should be used for the outermost function. The function op is a scope and should be used as the scope for the Ops that define it. A ValueDecl is in scope if it is in the function's scope, or if it was created with the function as scope.

ParameterOp(scope, index) is a ValueDecl for the corresponding parameter of the scope definition.

ReturnOp(scope, {arg}) makes arg the return value from the scope.

    auto cluster_0 = Computation::make(global_scope, {{element_type_float, {7, 3}},
                                                      {element_type_float, {3},
                                                      {element_type_float, {32, 7}},
                                                      {element_type_float, {32, 7}},
                                                      {element_type_float, {32, 3}});
    auto arg3 = Parameter::make(cluster_0, 3);
    auto broadcast_1 = Braodcast::make(cluster_0, {arg3}, {1});
    auto arg2 = Parameter::make(cluster_0, 2);
    auto arg0 = Parameter::make(cluster_0, 0);
    auto dot = Dot::make(cluster_0, {arg2, arg0});
    auto ret = Return::make(cluster_0, dot);