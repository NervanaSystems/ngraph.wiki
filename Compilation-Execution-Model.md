# System Organization
* Frameworks such as TensorFlow, mxnet, or neon.
  * User interacts with the frameworks
  * Framework does some analysis of its own, such as TensorFlow -> XLA
  * Framework is responsible for saving/restoring models
* Framework bridge interact with ngraph:
  * Build a graph
  * Allocate tensor handles
  * Compile a graph to get a function handle
  * Invoke function handles on tensor handles
# Ngraph Components
* Tensor API
  * Runtime (live tensors)
    * Building-blocks for tensor handles needed by bridges
    * Contents of literal tensors in models
    * Must support layouts needed for framework interaction
    * Non-framework layouts for efficient computation
  * Graph compile-time (descriptions of tensors)
    * Type (element-type/shape, layout constraints)
      * Element types and shapes are fixed when the graph is built
      * Graph polymorphic features such as varying lengths are handled by the framework
    * Aliasing to other tensors (reshape, flatten, etc.)
* Graph API
  * Extensible set of ops
    * Bridge may define ops to simplify the bridge
    * Transformers may define ops for specific kernels
    * User-defined ops, such as binary plugins (CTC)
  * Ops produce one value from zero or more arguments.
    * A value can be a tensor or a tuple of zero or more values (including tuples)
    * Each argument is the value of an op
    * Most ops have tensors for their arguments and value
    * The Tuple op produces a tuple from its arguments.
    * GetTupleElement (XLA name) returns a tuple element.
    * Ops may have additional non-argument parameters, such as axes or a function, which are not values
  * A Function defines something that can produce a value from arguments
    * Bridge supplies arguments and result
    * Function arguments are associated with parameter, which are value source ops
    * Result comes from the value of an op (use tuple to return multiple values)
      * Argument closure over the result op is the function graph
        * All parameters in closure must be function parameters
    * Type information must be supplied for function parameters and result before graph compilation
      * Optional but preferred for values of intermediate ops
      * Graph construction may detect errors earlier if types can be provided during construction
* Graph Compilation
  * Fill in missing types, verify bridge-supplied types are correct
  * Convert ops to input/output format (execution graph format). This means everything is a tensor.
    * Tuples expanded to tensors
      * (X, (Y, Z)) --> X, Y, Z
    * Outputs are op tensor results
    * Inputs are all arg tensors, associated with an output
    * Layout information provided for external tensors (function inputs/outputs)
  * Transformation (Sketch)
    * Passes:
      * Graph passes (only work with dataflow): Replace subsets of ops with new subsets of ops.
        * Layout: ensure ops have data in supported format
      * Choose an initial execution order
      * Execution passes (include execution order): Replace subsequences of ops with new subsequences
        * Sequence fusion
        * Memory sharing
      * Code generation
    * Pass support
      * Pattern matcher
      * Splicer
* Function Execution
  * Caller provides tensors for the inputs and outputs
  * Runtime provides memory for temporaries as a block (functions can be called from multiple threads)
  * Generated code executes