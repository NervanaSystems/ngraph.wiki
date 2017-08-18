This is a description of building a description of an ngraph function using a C++ library. It is very easy to confuse C++ terms with their counterparts in the ngraph function and the C++ representations of those counterparts.

The ngraph functions we are describing produce a value from zero or more input values, so we begin with the descriptions of these values, which we will call ngraph values. 

Abstractly, an ngraph value can be:
* a tensor view,
* a tuple of 0 or more ngraph values.

It is very tempting to define a C++ class for an ngraph value, but it would not be a class that we actually used for anything because our goal is to turn the ngraph function into code that uses native C++ values like arrays. But, for illustration only, it would look like:

    class Value
    {
    };

    class TensorView : public Value
    {
    };

    class Tuple : public Value
    {
       vector<shared_ptr<Value> > m_elts;
    };

Although we do not need ngraph values in C++, we do need classes that describe the ngraph values. These descriptions include an ngraph type, which is like an API for the value, plus additional information about how that API is implemented. Some of this information may not be filled in until after graph building.

The types are something like this:

    class ValueType
    {
    };

    class TensorViewType : public ValueType
    {
      ElementType m_element_type;
      list<size_t> m_shape;
    };

    class TupleType : public ValueType
    {
        vector<shared_ptr<ValueType> > m_element_types;
    };

The actual classes include ways to branch based on whether a ValueType is a TupleType or a TensorViewType.

We use descriptors to represent values that would appear in a function's execution.

    class ValueDescriptor
    {
      virtual shared_ptr<ValueType> value_type() const = 0;
    };

    class TensorViewDescriptor : public ValueDescriptor
    {
      virtual shared_ptr<TensorDescriptor> tensor() const;
      shared_ptr<TensorViewType> value_type() const override;
    };

    class TupleDescriptor : public ValueDescriptor
    {
      shared_ptr<TupleType> value_type() const override;
      vector<shared_ptr<ValueDescriptor> > m_element_descriptors;
    };

Most (all?) ValueDescriptors are are ops, so the BaseOp class is derived from ValueDescriptor.

An op is constructed from an execution scope, a sequence of ValueDecls, and any additional parameters specific to the kind of op. The execution scope is the function being defined (see below). Each ValueDecl is associated with its respective InputDecl. The types of the inputs must be consistent for the op (for example, the inputs of a BinaryElementwiseOp must have the same type) and are used to compute the ValueType for the output. All ValueDecls must be in scope, as determined by the scope.

Function(scope, sequence<ValueType> ValueType) creates a function, which is defined by a sub-graph. The global execution scope should be used for the outermost function. The function is a scope and should be used as the scope for the Ops that define it. A ValueDecl is in scope if it is in the function's scope, or if it was created with the function as scope.

There are some special ops:

GetOp(scope, {tuple}, index) accesses the specified value in the tuple.

ParameterOp(scope, index) is a ValueDescriptor for the corresponding parameter of the scope definition.

ReturnOp(scope, {arg}) makes arg the return value from the scope.

    auto cluster_0 = Function::make(global_scope,
                                    TensorViewType::make(element_type_float, {32, 3}),
                                    {TensorViewType::make(element_type_float, {7, 3}),
                                     TensorViewType::make(element_type_float, {3}),
                                     TensorViewType::make(element_type_float, {32, 7}),
                                     TensorViewType::make(element_type_float, {32, 7})});
    auto arg3 = Parameter::make(cluster_0, 3);
    auto broadcast_1 = Broadcast::make(cluster_0, {arg3}, {1});
    auto arg2 = Parameter::make(cluster_0, 2);
    auto arg0 = Parameter::make(cluster_0, 0);
    auto dot = Dot::make(cluster_0, {arg2, arg0});
    auto ret = Return::make(cluster_0, dot);