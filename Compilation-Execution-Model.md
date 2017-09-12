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
  * Runtime
    * Building-blocks for tensor handles needed by bridges
    * Contents of literal tensors in models
    * Must support layouts needed for framework interaction
    * Non-framework layouts for efficient computation
  * Compile-time
    * Type (element-type/shape, layout constraints)
    * Aliasing to other tensors (reshape, flatten, etc.)
* Graph API
  * Extensible set of ops
    * Bridge may define ops to simplify the bridge
    * Transformers may define ops for specific kernels
    * User-defined ops, such as binary plugins (CTC)
  * Ops have zero or more arguments, one value
    * Values are tensors or tuples of values (which could include tuples)
    * Types are static at graph definition time.
  * Function wraps a graph
    * Parameters (places to pass tensors) are source ops in the graph
    * Result is an op (use tuple to return multiple values)
* Graph Compilation
  * Fill in missing types, verify bridge-supplied types are correct
  * Convert ops to input/output format (execution graph format)
    * Tuples expanded to tensors
    * Outputs are op tensor results
    * Inputs are all arg tensors, associated with an output
    * Layout information provided for external tensors (function inputs/outputs)
  * Transformation
    * Graph: Replace subsets of ops with new subsets of ops
      * Layout: ensure ops have data in supported format
    * Choose an initial execution order
    * Replace subsequences of ops with new subsequences
      * Sequence fusion
      * Memory sharing
    * Code generation
* Function Execution
  * Caller provides tensors for the inputs and outputs
  * Runtime provides memory for temporaries as a block (functions can be called from multiple threads)
  * Generated code executes