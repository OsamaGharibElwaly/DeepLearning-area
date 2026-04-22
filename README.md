# 50 Deep Learning Concepts - Complete Curriculum

## Phase 1: Foundations

|    | Definition Name                        | Define                                                                                                                                                                                | Why                                                                                                       |
|----|---------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------|
| 1  | Tensors & Data Representation         | Multi-dimensional arrays (scalar → vector → matrix → higher dimensions) that store data and parameters.                                                                              | Fundamental data structure in PyTorch & TF; everything (inputs, weights, outputs, gradients) is a tensor.    |
| 2  | Automatic Differentiation (Autograd) | Algorithm that automatically computes gradients of a function (loss) with respect to parameters using the chain rule.                                                                | Eliminates manual gradient calculation; core engine for backpropagation in both frameworks.                      |
| 3  | Basic Arithmetic & Broadcasting       | Element-wise operations (+, -, *, /) and automatic expansion of smaller tensors to match larger ones' shapes without copying data.                                                    | Enables efficient vectorized computations without explicit loops; memory efficient.                             |
| 4  | Gradient Descent Intuition            | Iterative optimization algorithm that moves parameters in the opposite direction of the loss gradient to minimize the loss function.                                                 | Foundation of how neural networks learn; understanding this demystifies training.                             |
| 5  | Simple Linear Regression (from scratch) | Model predicting scalar output as linear combination of input features: `y = Wx + b` where W is weight and b is bias.                                                                  | Simplest learning problem to understand forward pass, loss computation, and gradient update cycle.             |
| 6  | Loss Functions (MSE, MAE, Cross-Entropy) | Functions measuring the difference between predicted and true outputs. `MSE: mean((y_pred - y_true)²); MAE: mean(|y_pred - y_true|); Cross-Entropy: -sum(y_true * log(y_pred)).` | Guides optimization; different tasks require different loss functions (regression vs classification).        |
| 7  | Train/Validation/Test Split           | Partitioning dataset into three subsets: Train (60-80% for learning), Validation (10-20% for tuning), Test (10-20% for final evaluation).                                          | Prevents overfitting; validation helps tune hyperparameters without touching test data.                       |
| 8  | Data Loaders & Batching              | Utilities that load data in small batches (e.g., 32, 64 samples) and shuffle them, feeding to model iteratively.                                                                  | Enables training on datasets larger than RAM; batch training stabilizes gradient updates.                     |
| 9  | Model Building Basics (Sequential API)| Linear stack of layers where data flows sequentially from input to output without branching.                                                                                       | Simplest way to build neural networks; perfect for understanding layer-by-layer construction.                |
| 10 | Training Loop (forward, backward, update) | Core cycle: (1) Forward pass - compute predictions, (2) Loss computation, (3) Backward pass - compute gradients, (4) Update parameters using optimizer.                            | The heartbeat of deep learning; every framework implements this pattern.                                     |

## Phase 2: Neural Networks Core

|    | Definition Name                        | Define                                                                                                                                                                             | Why                                                                                                     |
|----|---------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|
| 11 | Perceptron & Activation Functions      | Perceptron: single neuron computing `activation(Wx + b)`. Activation functions: `Sigmoid (0 to 1)`, `Tanh (-1 to 1)`, `ReLU (max(0,x))`.                                       | Introduce non-linearity; without them, deep networks collapse to linear models.                       |
| 12 | Multi-Layer Perceptron (MLP)          | Neural network with input layer, one or more hidden layers, and output layer; each neuron connects to all neurons in adjacent layers.                                             | Foundation of deep learning; universal approximator theorem guarantees it can learn any function.      |

# Backpropagation Algorithm
Efficient algorithm to compute gradients of loss w.r.t all parameters by applying chain rule backwards from output to input. 

Enables training of multi-layer networks; discovered in 1986, revived deep learning.

# Weight Initialization (Xavier, He)
Strategies to set initial weights: 
- **Xavier** (for Sigmoid/Tanh): variance = 1/fan_in; 
- **He** (for ReLU): variance = 2/fan_in.

Prevents vanishing/exploding gradients; critical for training deep networks successfully.

# Optimizers (SGD, Momentum, Adam)
Algorithms updating parameters: 
- **SGD** uses fixed learning rate; 
- **Momentum** adds velocity; 
- **Adam** adapts learning rate per parameter.

Different optimizers converge faster/better; Adam is default for most modern tasks.

# Learning Rate Scheduling
Techniques to change learning rate during training: 
- step decay, 
- exponential decay, 
- cosine annealing, 
- warmup.

Improves convergence; high LR early for fast progress, low LR later for fine-tuning.

# Overfitting & Underfitting
Overfitting: model memorizes training data but fails on new data. 
Underfitting: model too simple to capture patterns.

Core diagnostic concepts; guides architecture and regularization decisions.

# Regularization (L1, L2, Dropout)
Techniques to reduce overfitting: 
- **L1/L2** add penalty to large weights; 
- **Dropout** randomly disables neurons during training.

Essential for generalization; prevents model from relying too heavily on specific features.

# Batch Normalization
Layer that normalizes activations to zero mean and unit variance within each batch, then scales/shifts with learnable parameters.

Stabilizes training, enables higher learning rates, reduces sensitivity to initialization.

# Model Evaluation (Accuracy, Precision, Recall, F1)
Metrics for classification: 
- Accuracy = correct/total; 
- Precision = TP/(TP+FP); 
- Recall = TP/(TP+FN); 
- F1 = harmonic mean of Precision & Recall.

Accuracy alone is misleading for imbalanced data; these metrics provide deeper insight.

## Phase 3: Computer Vision

# Convolution Operation
Sliding a small filter (kernel) over input image, computing dot product at each position to produce feature map.

Extracts spatial features (edges, textures) with fewer parameters than fully connected layers.

# Padding, Stride, Dilation
- **Padding**: adding zeros around input. 
- **Stride**: steps between kernel positions. 
- **Dilation**: spaces between kernel elements.

Controls output size and receptive field; stride downsamples, dilation captures larger patterns.

# Convolutional Layer & Channels
Layer with multiple filters (each detecting different features). Input/output have channels (RGB=3, feature maps=any number).

Enables hierarchical feature learning: first layers detect edges, deeper layers detect objects.

# Pooling (Max, Average)
Downsampling operation: 
- **Max pooling** takes maximum in window; 
- **Average pooling** takes mean.

Reduces spatial dimensions.

Provides translation invariance, reduces computation, controls overfitting.

# Flatten & Dense Layers After Conv
Converting multi-dimensional feature map (H,W,C) into 1D vector to feed into standard dense (fully connected) layers. Bridges convolutional feature extraction with final classification/regression decision.

# CNN Architectures (LeNet, AlexNet)
Classic ConvNet designs: LeNet (1998) for digits; AlexNet (2012) with ReLU, Dropout, large conv layers. Historical milestones; understanding them reveals how CNNs evolved to dominate vision.

# Transfer Learning (with CNNs)
Using pre-trained network (trained on ImageNet) as feature extractor or fine-tuning on new dataset. Saves massive time/compute; state-of-the-art for small datasets.

# Data Augmentation for Images
Creating modified versions of training images: rotation, flipping, cropping, color jitter, zoom. Artificially expands dataset; dramatically improves generalization for vision tasks.

# Object Detection (intuition)
Beyond classification: locate objects with bounding boxes. Two-stage (R-CNN) vs single-stage (YOLO, SSD) approaches. Real-world vision requires detection, not just classification.

# Image Segmentation (intuition)
Pixel-level classification: semantic (per-pixel class) vs instance (separate objects of same class). Critical for medical imaging, autonomous driving, scene understanding.

## Phase 4: Recurrent & Sequential Models

### Definitions

1. **Sequential Data & Time Series**  
   Data where order matters: text, audio, stock prices, sensor readings. Each sample depends on previous ones. Most real-world data is sequential; standard feedforward networks ignore temporal structure.

2. **Recurrent Neural Networks (RNN)**  
   Network with hidden state that persists across time steps; same weights applied at each step. Introduces memory; can process variable-length sequences.

3. **RNN Forward & Backpropagation Through Time (BPTT)**  
   Forward: unroll RNN through time steps. Backward: compute gradients by summing contributions from all time steps. Understanding this explains RNN training complexity and vanishing gradient issues.

4. **Vanishing/Exploding Gradients in RNNs**  
   Gradients become extremely small (vanishing) or large (exploding) when backpropagated through many time steps. Major RNN limitation; prevents learning long-range dependencies.

5. **Long Short-Term Memory (LSTM)**  
   Advanced RNN with gating mechanisms: forget gate, input gate, output gate; maintains cell state separately from hidden state. Solves vanishing gradient; can learn dependencies over hundreds of steps.

6. **Gated Recurrent Unit (GRU)**  
   Simplified LSTM with 2 gates (reset, update); combines cell state and hidden state. Similar performance to LSTM with fewer parameters; computationally lighter.

   # Advanced & Modern Topics

## Bidirectional RNNs
- Two RNNs processing sequence forward and backward; outputs concatenated at each time step.
- Provides context from both past and future; essential for NLP tasks like NER.

## Sequence-to-Sequence (Seq2Seq)
- Architecture with encoder (processes input sequence) and decoder (generates output sequence), connected by context vector.
- Foundation of machine translation, text summarization, chatbots.

## Attention Mechanism
- Allows decoder to look at all encoder hidden states (weighted sum) when generating each output token, instead of fixed context vector.
- Breakthrough for long sequences; solves information bottleneck of basic Seq2Seq.

## Transformers (intuition)
- Architecture based solely on self-attention (no recurrence). Processes all positions in parallel using queries, keys, values.
- Foundation of modern LLMs (GPT, BERT, LLaMA); scales better than RNNs.

## Embeddings (Word, Token)
- Dense vector representations mapping discrete tokens (words, items) to continuous space; similar items have similar vectors.
- Enables neural networks to handle categorical data; Word2Vec, GloVe, learned embeddings.

## Self-Attention & Multi-Head Attention
- Self-attention: each position attends to all positions in same sequence. Multi-head: multiple attention mechanisms in parallel.
- Core of Transformers; captures complex relationships regardless of distance.

## Positional Encoding
- Adding positional information to input embeddings (sinusoidal or learned) since Transformers have no inherent order.
- Makes Transformers aware of sequence order without recurrence.

## Encoder-Only vs Decoder-Only vs Encoder-Decoder
- Encoder-only (BERT): bidirectional for understanding. 
- Decoder-only (GPT): unidirectional for generation. 
- Encoder-decoder (T5): for translation/summarization.
- Different architectures for different tasks; understanding this guides model selection.

## Generative Models (VAE, GAN)
- VAE: encoder-decoder with latent space regularization. 
- GAN: generator vs discriminator adversarial training.
- Enables data generation (images, text, audio); fundamental for creative AI.

## Diffusion Models
- Iteratively add noise to data, then learn to reverse process (denoise). Generates by starting from pure noise.
- State-of-the-art for image generation (DALL-E, Stable Diffusion); outperforms GANs.

## Autoencoders
- Network compressing input to lower-dimensional bottleneck (encoder) then reconstructing (decoder).
- Dimensionality reduction, denoising, anomaly detection, pretraining.

## Model Saving, Loading, & Checkpointing
- Saving model weights and architecture during training (checkpoints) and reloading for inference or resuming training.
- Essential for long training runs, deployment, collaboration.

## GPU Training & Mixed Precision
- Using CUDA/GPUs for parallel computation; mixed precision uses both float16 and float32 for faster training with less memory.
- Modern DL requires GPU; mixed precision can double speed while maintaining accuracy.

## Deployment (ONNX, TensorRT, TorchScript)
- Converting trained models to optimized formats for production: ONNX (interoperable), TensorRT (NVIDIA optimized), TorchScript (PyTorch native).
- Bridges research to production; enables inference on mobile, web, edge devices.

---
# Pytorch AREA:

📁 Module 1: PyTorch Main Components
File: 01_pytorch_main_components.md

markdown
# PyTorch Main Components

PyTorch is a flexible and powerful library for deep learning that provides a comprehensive set of tools for building, training, and deploying machine learning models.

## PyTorch Components for Basic Deep Learning

Some of the basic PyTorch components include:

### Tensors
N-dimensional arrays that serve as PyTorch's fundamental data structure. They support automatic differentiation, hardware acceleration, and provide a comprehensive API for mathematical operations.

### Autograd
PyTorch's automatic differentiation engine that tracks operations performed on tensors and builds a computational graph dynamically to be able to compute gradients.

### Neural Network API
A modular framework for building neural networks with pre-defined layers, activation functions, and loss functions. The `nn.Module` base class provides a clean interface for creating custom network architectures with parameter management.

### DataLoaders
Tools for efficient data handling that provide features like batching, shuffling, and parallel data loading. They abstract away the complexities of data preprocessing and iteration, allowing for optimized training loops.

## PyTorch Compiler

The PyTorch compiler is a suite of tools that optimize model execution and reduce resource requirements.
📁 Module 2: Torch Compiler Overview
File: 02_torch_compiler.md

markdown
# torch.compiler

`torch.compiler` is a namespace through which some of the internal compiler methods are surfaced for user consumption. The main function and the feature in this namespace is `torch.compile`.

`torch.compile` is a PyTorch function introduced in PyTorch 2.x that aims to solve the problem of accurate graph capturing in PyTorch and ultimately enable software engineers to run their PyTorch programs faster.

## Underlying Technologies

### TorchDynamo (torch._dynamo)
An internal API that uses a CPython feature called the Frame Evaluation API to safely capture PyTorch graphs. Methods that are available externally for PyTorch users are surfaced through the `torch.compiler` namespace.

### TorchInductor
The default `torch.compile` deep learning compiler that generates fast code for multiple accelerators and backends. For NVIDIA, AMD and Intel GPUs, it leverages OpenAI Triton as the key building block.

### AOT Autograd
Captures not only the user-level code, but also backpropagation, which results in capturing the backwards pass "ahead-of-time". This enables acceleration of both forwards and backwards pass using TorchInductor.

## Supported Backends

### Training & Inference Backends

| Backend | Description |
|---------|-------------|
| `torch.compile(m, backend="inductor")` | Uses the TorchInductor backend |
| `torch.compile(m, backend="cudagraphs")` | CUDA graphs with AOT Autograd |
| `torch.compile(m, backend="ipex")` | Uses IPEX on CPU |

### Inference-Only Backends

| Backend | Description |
|---------|-------------|
| `torch.compile(m, backend="tensorrt")` | Uses Torch-TensorRT for inference optimizations |
| `torch.compile(m, backend="ipex")` | Uses IPEX for inference on CPU |
| `torch.compile(m, backend="tvm")` | Uses Apache TVM for inference optimizations |
| `torch.compile(m, backend="openvino")` | Uses OpenVINO for inference optimizations |

> **Note:** In some cases, the terms `torch.compile`, TorchDynamo, `torch.compiler` might be used interchangeably.

> **Warning:** `torch.compile` may not support recently released major versions of Python.
📁 Module 3: Getting Started with torch.compile
File: 03_torch_compile_getting_started.md

markdown
# Getting Started with torch.compile

## Basic Example

```python
import torch

def fn(x):
    a = torch.cos(x)
    b = torch.sin(a)
    return b

new_fn = torch.compile(fn, backend="inductor")
input_tensor = torch.randn(10000).to(device="cuda:0")
a = new_fn(input_tensor)
How It Works
The single most important optimization that inductor performs is fusion. In the example above, we can turn 2 reads (x, a) and 2 writes (a, b) into 1 read (x) and 1 write (b), which is crucial especially for newer GPUs where the bottleneck is memory bandwidth rather than compute.

Another major optimization that inductor provides is automatic support for CUDA graphs, which help eliminate the overhead from launching individual kernels from a Python program.

Generated Triton Kernel
When you run with TORCH_COMPILE_DEBUG=1, you can see the generated kernel:

python
@pointwise(size_hints=[16384], ...)
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, other=0.0)
    tmp1 = tl.cos(tmp0)
    tmp2 = tl.sin(tmp1)
    tl.store(out_ptr0 + (x0 + tl.zeros([XBLOCK], tl.int32)), tmp2, xmask)
Using a Pretrained Model
HuggingFace Transformers
python
import torch
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained("bert-base-uncased").to(device="cuda:0")
model = torch.compile(model, backend="inductor")  # Only one line changed

text = "Replace me by any text you'd like."
encoded_input = tokenizer(text, return_tensors='pt').to(device="cuda:0")
output = model(**encoded_input)
TIMM (PyTorch Image Models)
python
import timm
import torch

model = timm.create_model('resnext101_32x8d', pretrained=True, num_classes=2)
opt_model = torch.compile(model, backend="inductor")
opt_model(torch.randn(64, 3, 7, 7))
ResNet50
python
import torch

model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
opt_model = torch.compile(model, backend="inductor")
opt_model(torch.randn(1, 3, 64, 64))
text

---

## 📁 Module 4: Core Concepts - Non-Strict Tracing

**File:** `04_core_concepts_non_strict_tracing.md`

```markdown
# Non-strict Tracing Programming Model

## Summary

- **Non-strict tracing** is a way to trace Python code that is less strict than Dynamo, but may result in silent incorrectness.
- Non-strict tracing runs a Python function and uses Python and PyTorch's operator overloading capabilities to record what Tensor operations occurred during execution into a trace.
- A function is **non-strict traceable** if it complies with some constraints, namely, that the function is **pure** and does not directly manipulate `Tensor.data_ptr()`.
- Non-strict tracing may **specialize** on certain variables and treat them as **constants**, baking the values of the variables into the trace.

## Using make_fx

`make_fx` is the main entrypoint for non-strict tracing:

```python
from torch.fx.experimental.proxy_tensor import make_fx

def f(x):
    if x.shape[0] > 2:
        return x ** 2 / 6
    else:
        return x * 3

x = torch.randn(3)
gm = make_fx(f, tracing_mode="fake")(x)
gm.print_readable()
Pure Functions Requirement
Non-strict tracing is sound only on pure functions. A pure function has:

Determinism - Given the same inputs, always returns the same output

No side effects - Doesn't modify external state or perform I/O

Explicit input/output - All inputs via parameters, all outputs returned

Example: Global Variable Access (Impure)
python
var = torch.tensor(1)
def function_with_global_access(y):
    return y + var

x = torch.tensor([0, 1, 2])
gm = make_fx(function_with_global_access, tracing_mode="fake", _allow_non_fake_inputs=True)(x)

# After changing the global, captured graph produces different result
var = torch.tensor(2)
print("Original:", function_with_global_access(x))  # Uses new var
print("Graph:", gm(x))  # Uses old var from capture time
Fixed Version - Make var an explicit input
python
def function_fixed(y, var):
    return y + var

var = torch.tensor(3)
gm = make_fx(function_fixed, tracing_mode="fake")(x, var)
Specialization and Constants
All non-Tensor variables are treated as constant during Non-strict Tracing:

python
def f(x, y):
    return x + y

x = torch.tensor([0, 1, 2])
y = 3.14
gm = make_fx(f, tracing_mode="fake")(x, y)
gm.print_readable()  # 3.14 is a constant in the graph
text

---

## 📁 Module 5: Draft Export

**File:** `05_draft_export.md`

```markdown
# Draft Export

> **Warning:** This feature is not meant to be used in production. It is designed as a tool for debugging torch.export tracing errors.

Draft-export is a version of export which will always successfully export a graph, even if there are potential soundness issues. These issues are compiled into a report for clearer visualization.

## What Errors Does It Catch?

- Guard on data-dependent errors
- Constraint violation errors
- Missing fake kernels
- Incorrectly written fake kernels

## How It Works

Draft-export uses **real tensor tracing** to guide the process. For every operation on a fake tensor, draft-export also runs the operator on stored real tensors from the example inputs.

This allows it to:
1. Evaluate guards using real tensor values
2. Add runtime asserts to the graph
3. Handle custom operators without fake kernels

## Basic Usage

```python
class M(torch.nn.Module):
    def forward(self, x, y, z):
        res = torch.ops.mylib.foo2(x, y)
        a = res.item()
        a = -a
        a = a // 3
        a = a + 5
        z = torch.cat([z, z])
        torch._check_is_size(a)
        torch._check(a < z.shape[0])
        return z[:a]

inp = (torch.tensor(3), torch.tensor(4), torch.ones(3, 3))

# Instead of torch.export.export()
ep = torch.export.draft_export(M(), inp)
Debugging with tlparse
After running draft-export, you'll see:

text
WARNING: 2 issue(s) found during export...
To view the report, run:
    tlparse /tmp/export_.../dedicated_log_...log --export
Or view errors in Python:

python
print(ep._report)
Generating Fake Kernels
If a custom operator lacks a fake implementation:

python
with torch._library.fake_profile.unsafe_generate_fake_kernels(ep._report.op_profiles):
    decomp = ep.run_decompositions()

# Save the profile
save_op_profiles(ep._report.op_profiles, "op_profile.yaml")

📁 Module 2: Draft Export & Advanced Export Concepts
File: 02_draft_export_and_advanced.md

markdown
# Draft Export & Advanced Export Concepts

## Draft Export - Fake Kernel Generation

### Operator Profile Example

When working with custom operators, `draft_export` generates profiles. For example, `mylib.foo.default`'s profile contains only one profile, which says that for 2 input tensors of rank 2, dtype `torch.float32`, device `cpu`, we will return one tensor of rank 2, dtype `torch.float32`, and device `cpu`.

Using the context manager, it will generate a fake kernel where given 2 input tensors of rank 2 (and the other tensor metadata), we will output one tensor of rank 2 (and the other tensor metadata).

### Supporting Multiple Input Types

If the operator also supports other input ranks, you can add the profile to this list of profiles, either by:
- Manually adding it into the existing profile
- Rerunning `draft_export` with new inputs to get new profiles

This ensures the generated fake kernel supports more input types. Otherwise it will error.

### Where to Go From Here

After successfully creating an `ExportedProgram` using `draft_export`, you can:
1. Use compilers like `AOTInductor` to optimize performance
2. Produce a runnable artifact for deployment
3. Use the generated report to identify and fix `torch.export` errors

---

## The Zero-One Specialization Problem

### What Is It?

In `torch.compile`, we **specialize automatically on inputs with sizes 0 or 1** and assume that any remaining inputs cannot be 0 or 1.

### Why Does This Happen?

This simplifies tasks like:
- Contiguity checks
- Broadcasting checks
- Avoiding extra guards

### The Problem

This causes issues for **sparse models** with many symbolic integers that have tensors of size 0, 1, or 2.

Example: Hand tracking where dimension size `N = 0`, `1`, or `2` may lead to different graph behaviors. Simply hoping the `N > 2` model generalizes can expose soundness issues.

### Key Insight

While it's possible to stop specializing on 0/1 upfront, executing normal PyTorch code often reintroduces 0/1 guards, as many conditions in PyTorch check for values being 0 or 1.

### See Also
- Dynamic shapes documentation
- torch.export documentation
- What is a specialization
- Backed vs Unbacked SymInts

---

## torch.export API Reference

### Core Functions

| Function | Description |
|----------|-------------|
| `torch.export.export` | Main export function |
| `torch.export.save` | Save exported program |
| `torch.export.load` | Load exported program |
| `torch.export.draft_export` | Debug version of export |
| `torch.export.register_dataclass` | Register custom input types |

### Key Classes

- **ExportedProgram** - The main output container
- **Dim** - For dynamic shape specification
- **ShapesCollection** - Collection of dynamic shapes

### Modules

- `torch.export.unflatten` - Restore module hierarchy
- `torch.export.decomp_utils` - Decomposition utilities
- `torch.export.passes` - Graph optimization passes
- `torch.export.custom_ops` - Custom operator support
- `torch.export.graph_signature` - Graph input/output metadata

---

## torch.export Programming Model

### Basics of Tracing

`torch.export.export` captures a graph by:
1. Tracing execution on "example" inputs
2. Recording PyTorch operations along the traced path
3. Capturing conditions that guard correctness

### Strict vs Non-Strict Tracing

| Mode | Method | Pros | Cons |
|------|--------|------|------|
| **Non-Strict** | Normal Python interpreter with fake Tensors | Supports all Python features | Fewer guarantees |
| **Strict** | TorchDynamo bytecode analysis | Additional Python-level safety | Some Python features unsupported |

> **Recommendation:** Use **non-strict mode** (soon to be default)

### Static vs Dynamic Values

#### Static Values
- Fixed at export time
- Hard-coded into graph
- Cannot change between runs
- Example: `y = 3` in `forward(x, y)`

```python
class MyMod(torch.nn.Module):
    def forward(self, x, y):
        z = y + 7
        return x + z

# y=3 is static → becomes constant 10 in graph
m = torch.export.export(MyMod(), (torch.randn(1), 3))
# Result: add = torch.ops.aten.add.Tensor(arg0_1, 10)
Dynamic Values
Can change from run to run

Behave like normal function arguments

Which Values Are Static vs Dynamic?
Type	Status
Tensor data	Dynamic
Tensor shapes	Static by default (can override)
Tensor device/dtype	Static
Python primitives (int, float, bool, str)	Static
Container structure (list length, dict keys)	Static
Container elements	Recursive rules
Input Types
Supported by default:

Tensor

Python primitives (int, float, bool, str, None)

Python containers (list, tuple, dict, namedtuple)

Custom types: Must be registered as PyTree

python
@dataclass
class Input:
    f: torch.Tensor
    p: torch.Tensor

import torch.utils._pytree as pytree
pytree.register_dataclass(Input)

class M(torch.nn.Module):
    def forward(self, x: Input):
        return x.f + 1

torch.export.export(M(), (Input(f=torch.ones(10,4), p=torch.zeros(10,4)),))
Optional Inputs
Optional inputs are specialized to their default values. The exported program loses defaulting behavior:

python
class M(torch.nn.Module):
    def forward(self, x, y=None):
        if y is not None:
            return y * x
        return x + x

# With y passed → graph includes multiplication
# Without y → graph includes addition only
Control Flow
Static Control Flow
Python control flow over static values works transparently

Graph only contains the branch taken at export time

Loops are unrolled

Dynamic Control Flow
Shape-Dependent:

Condition depends on dynamic shape

We know concrete value during tracing

Emit guard and continue

Data-Dependent:

Must use explicit PyTorch operators (torch.cond, torch.map)

Cannot use Python if/else

python
# ❌ Wrong - data-dependent if
class M_old(torch.nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x.sin()
        else:
            return x.cos()

# ✅ Correct - using torch.cond
class M_new(torch.nn.Module):
    def forward(self, x):
        return torch.cond(
            pred=x.sum() > 0,
            true_fn=lambda x: x.sin(),
            false_fn=lambda x: x.cos(),
            operands=(x,),
        )
Symbolic Shapes
Key Concepts
Symbol - Variable representing a dynamic Tensor shape

Backed dynamic shapes - We know concrete value (from example inputs)

Unbacked dynamic shapes - Depend on input data, unknown concrete value

Fake Implementations
During tracing, we use fake Tensors (shape metadata, no data). Each operator needs a "meta" implementation:

python
def meta_index_select(self, dim, index):
    result_size = list(self.size())
    if self.dim() > 0:
        result_size[dim] = index.numel()
    return self.new_empty(result_size)
Custom Operators
Define custom operators with fake implementations:

python
@torch.library.custom_op("mylib::sin", mutates_args=())
def sin(x: Tensor) -> Tensor:
    x_np = x.numpy()
    y_np = np.sin(x_np)
    return torch.from_numpy(y_np)

@torch.library.register_fake("mylib::sin")
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)
Module State Rules
State Type	Can Read?	Can Update?	Notes
Static regular attribute	✅	✅	Values burned into graph
Dynamic regular attribute (Tensor)	✅	❌	Must be buffer
Buffer	✅	✅	In-place or assignment
Parameter	✅	❌	Use torch.no_grad
Developer Notes
The Developer Notes section contains in-depth technical documentation including:

Automatic Mixed Precision examples

Autograd mechanics

Broadcasting semantics

CUDA semantics

Distributed Data Parallel

Extending PyTorch

Frequently Asked Questions

Multiprocessing best practices

Numerical accuracy

Reproducibility

Serialization semantics

Getting Started with torch.compile
Basic Example
python
import torch

def fn(x):
    a = torch.cos(x)
    b = torch.sin(a)
    return b

new_fn = torch.compile(fn, backend="inductor")
input_tensor = torch.randn(10000).to(device="cuda:0")
a = new_fn(input_tensor)
Key Optimization: Fusion
The most important optimization inductor performs is fusion:

Before: 2 reads (x, a) and 2 writes (a, b)

After: 1 read (x) and 1 write (b)

This is crucial for GPUs where memory bandwidth is the bottleneck.

CUDA Graphs
Another major optimization: automatic CUDA graph support eliminates kernel launch overhead.

Inspecting Generated Code
bash
TORCH_COMPILE_DEBUG=1 python example.py
The generated Triton kernel shows fused operations:

python
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK):
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.cos(tmp0)   # fused
    tmp2 = tl.sin(tmp1)   # fused
    tl.store(out_ptr0 + (x0 + ...), tmp2, xmask)
Using Pretrained Models
HuggingFace Transformers:

python
from transformers import BertModel
model = BertModel.from_pretrained("bert-base-uncased").to("cuda")
model = torch.compile(model, backend="inductor")  # One line change
TIMM:

python
import timm
model = timm.create_model('resnext101_32x8d', pretrained=True)
opt_model = torch.compile(model, backend="inductor")
ResNet50:

python
model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
opt_model = torch.compile(model, backend="inductor")
text

---

## Summary of Module #2

This module covers:

| Section | Key Topics |
|---------|------------|
| **Draft Export** | Fake kernel generation, operator profiles, AOTInductor |
| **Zero-One Specialization** | Automatic specialization, sparse model issues |
| **Export API Reference** | Core functions, classes, modules |
| **Export Programming Model** | Static/dynamic values, control flow, symbolic shapes |
| **Developer Notes** | Index of advanced topics |
| **Getting Started** | torch.compile basics, fusion, Triton kernels |

---

📁 Module 3: Non-Strict Tracing & Core Concepts
File: 03_non_strict_tracing_and_core_concepts.md

markdown
# Non-Strict Tracing & Core Compiler Concepts

## Non-Strict Tracing Programming Model

### Summary

- **Non-strict tracing** is a way to trace Python code that is less strict than Dynamo, but may result in silent incorrectness.
- Non-strict tracing runs a Python function and uses Python and PyTorch's operator overloading capabilities to record what Tensor operations occurred during execution into a trace.
- A function is **non-strict traceable** if it complies with some constraints, namely, that the function is **pure** and does not directly manipulate `Tensor.data_ptr()`.
- Non-strict tracing may **specialize** on certain variables and treat them as **constants**, baking the values of the variables into the trace.

### Using make_fx

`make_fx` is the main entrypoint for non-strict tracing:

```python
from torch.fx.experimental.proxy_tensor import make_fx

def f(x):
    if x.shape[0] > 2:
        return x ** 2 / 6
    else:
        return x * 3

x = torch.randn(3)
gm = make_fx(f, tracing_mode="fake")(x)
gm.print_readable()
Pure Functions Requirement
Non-strict tracing is sound only on pure functions. A pure function has:

Determinism - Given the same inputs, always returns the same output

No side effects - Doesn't modify external state or perform I/O

Explicit input/output - All inputs via parameters, all outputs returned

Example 1: Global Variable Access (Impure)
python
var = torch.tensor(1)
def function_with_global_access(y):
    return y + var

x = torch.tensor([0, 1, 2])
gm = make_fx(function_with_global_access, tracing_mode="fake", _allow_non_fake_inputs=True)(x)

# After changing the global, captured graph produces different result
var = torch.tensor(2)
print("Original:", function_with_global_access(x))  # Uses new var
print("Graph:", gm(x))  # Uses old var from capture time
Fixed Version - Make var an explicit input:

python
def function_fixed(y, var):
    return y + var

var = torch.tensor(3)
gm = make_fx(function_fixed, tracing_mode="fake")(x, var)
Example 2: Side Effects (Printing)
python
def function_with_side_effect(y):
    print(y)  # Side effect!

x = torch.tensor([0, 1, 2])
gm = make_fx(function_with_side_effect, tracing_mode="fake")(x)
# The graph does NOT store the print statement
Example 3: Input List Mutation
python
lst = []
def function_with_input_list_mutation(lst):
    val = lst.pop()  # Mutates input!
    return val

# During tracing, the list shrinks
# During graph execution, the list does NOT shrink
No Direct data_ptr Manipulation
Directly manipulating Tensor.data_ptr is not non-strict traceable:

python
import ctypes

def function_with_data_ptr(tensor):
    ptr = tensor.data_ptr()
    ctypes_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int32))
    ctypes_ptr.contents.value += 1
    return tensor

# This will FAIL
make_fx(function_with_data_ptr, tracing_mode="fake")(tensor)
Specialization and Constants
All non-Tensor variables are treated as constant during Non-strict Tracing:

python
def f(x, y):
    return x + y

x = torch.tensor([0, 1, 2])
y = 3.14
gm = make_fx(f, tracing_mode="fake")(x, y)
gm.print_readable()  # 3.14 is a constant in the graph
Non-strict tracing also specializes on:

Properties of input Tensors (like x.shape[0] > 2)

Any variables not directly passed into the function

Core Concepts of torch.compile
Programming Model Overview
Understand how torch.compile works, including:

The programming model

Graph breaks

Compilation behavior

Key Components
Component	Description
TorchDynamo	Captures PyTorch graphs safely using Frame Evaluation API
TorchInductor	Default deep learning compiler generating fast code
AOT Autograd	Captures both forward and backward passes ahead-of-time
Graph Breaks
When TorchDynamo cannot capture a section of code, it creates a graph break:

Common causes of graph breaks:

Unsupported Python features

Printing/debugging statements

External function calls

Data-dependent control flow

NN Module Support
torch.compile works with standard nn.Module:

python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = MyModel()
compiled_model = torch.compile(model)
Backward Pass with torch.compile
AOT Autograd captures the backward pass ahead-of-time, enabling:

Fusion of backward operations

Better memory efficiency

Faster training

Performance Optimization
Memory Bandwidth vs Compute
For modern GPUs, the bottleneck is often memory bandwidth (how quickly data can be sent to GPU) rather than compute.

Fusion Benefits
Operation	Without Fusion	With Fusion
cos + sin	2 reads, 2 writes	1 read, 1 write
Memory access	Multiple passes	Single pass
Kernel launches	2 kernels	1 kernel
CUDA Graphs
Eliminates kernel launch overhead by:

Recording operations once

Replaying the entire graph

Reducing Python-to-C++ transition costs

Inspecting Performance
bash
# Enable debug output
TORCH_COMPILE_DEBUG=1 python script.py

# Check generated code in:
# /tmp/torchinductor_<username>/output_code.py
Dynamic Shapes
What Are Dynamic Shapes?
Tensor shapes that change between runs:

Batch size varies

Sequence length varies

Image dimensions vary

The Guard Model
torch.compile adds guards - runtime checks that verify shape assumptions:

python
# If compiled with batch_size = 32
# Guard checks: input.shape[0] == 32
# If fails, recompiles or falls back to eager
Backed vs Unbacked SymInts
Type	Description	Example
Backed	Concrete value known from example inputs	Batch size from input tensor
Unbacked	Value depends on input data	torch.nonzero().shape[0]
Data-Dependent Shapes
When shape depends on actual data values:

python
def forward(x):
    nz = x.nonzero()  # Shape depends on how many non-zero values
    return nz.shape[0]  # This is UNBACKED
Use torch._check() to add assertions:

python
def forward(x):
    nz = x.nonzero()
    torch._check(nz.shape[0] > 0)  # Assertion for compiler
    return nz.shape[0]
Advanced Topics
Writing Graph Transformations
You can write custom transformations on ATen IR:

python
from torch.fx import GraphModule

def my_transform(gm: GraphModule) -> GraphModule:
    # Modify the graph here
    return gm
Custom Backends
Register custom backends for torch.compile:

python
def my_backend(gm: GraphModule, example_inputs):
    # Convert to custom IR, optimize, run
    return compiled_function

torch._dynamo.register_backend("my_backend", my_backend)

@torch.compile(backend="my_backend")
def my_function(x):
    return x.sin()
Fake Tensors
Fake Tensors have:

Shape metadata

Dtype, device, stride info

NO actual data

Used during tracing to avoid expensive computations.

Troubleshooting FAQs
Common Issues
Issue	Solution
Graph breaks	Simplify code, avoid unsupported operations
Recompilation	Use static shapes or mark dynamic dimensions
Performance regression	Check backend choice, profile with TORCH_COMPILE_DEBUG
CUDA memory errors	Reduce batch size, use gradient checkpointing
Debugging Tools
bash
# Enable verbose logging
TORCH_LOGS="+dynamo" python script.py

# Export graphs for visualization
TORCH_COMPILE_DEBUG=1 python script.py

# Check graph breaks
torch._dynamo.explain(fn)(*inputs)
Reporting Issues
When reporting torch.compile issues, include:

Minimal reproducible example

TORCH_COMPILE_DEBUG=1 output

PyTorch version (torch.__version__)

GPU model and driver version

API Reference Quick Look
Core torch.compile Functions
python
torch.compile(fn, backend="inductor", mode=None, options=None)

torch.compiler.list_backends()  # List available backends

torch.compiler.reset()  # Clear compilation cache

torch.compiler.disable(fn)  # Disable compilation for a function

torch.compiler.assume_constant_result(fn)  # Mark function as constant

torch.compiler.is_compiling()  # Check if currently compiling
Configuration Options
python
torch._dynamo.config.verbose = True  # Verbose output
torch._dynamo.config.suppress_errors = False  # Don't suppress errors
torch._inductor.config.debug = True  # Inductor debug mode
Best Practices Summary
✅ DO
Use torch.compile with inductor backend for most cases

Profile with TORCH_COMPILE_DEBUG=1 to understand performance

Keep functions pure for non-strict tracing

Use torch.cond for data-dependent branches

Add torch._check() for unbacked shape assertions

❌ DON'T
Modify global state or use side effects in traced functions

Directly manipulate data_ptr in traced code

Expect Python control flow on dynamic values to work

Specialize on 0/1 shapes for sparse models

📚 Next Steps
Experiment with torch.compile on your models

Use TORCH_COMPILE_DEBUG=1 to inspect generated code

Learn about dynamic shapes for variable-sized inputs

Explore custom backends for specialized hardware

text

---

## Summary of Module #3

| Section | Key Topics |
|---------|------------|
| **Non-Strict Tracing** | make_fx, pure functions, specialization, data_ptr restriction |
| **Core Concepts** | Programming model, graph breaks, NN module support |
| **Performance** | Fusion, memory bandwidth, CUDA graphs, debugging |
| **Dynamic Shapes** | Guard model, backed/unbacked SymInts, data-dependent shapes |
| **Advanced Topics** | Graph transformations, custom backends, fake tensors |
| **Troubleshooting** | Common issues, debugging tools, reporting |
| **API Reference** | Core functions, configuration options |
| **Best Practices** | DO/DON'T checklist |

---
📁 Module 3: Getting Started with torch.compile
File: 03_getting_started_with_torch_compile.md

markdown
# Getting Started with torch.compile

## Basic Example

```python
import torch

def fn(x):
    a = torch.cos(x)
    b = torch.sin(a)
    return b

new_fn = torch.compile(fn, backend="inductor")
input_tensor = torch.randn(10000).to(device="cuda:0")
a = new_fn(input_tensor)
Key Optimization: Fusion
Pointwise ops in eager mode are suboptimal because each one needs to:

Read a tensor from memory

Make changes

Write back those changes

The single most important optimization that inductor performs is fusion.

In the example above:

Before: 2 reads (x, a) and 2 writes (a, b)

After: 1 read (x) and 1 write (b)

This is crucial for newer GPUs where the bottleneck is memory bandwidth (how quickly you can send data to a GPU) rather than compute.

CUDA Graphs
Another major optimization: automatic CUDA graph support eliminates overhead from launching individual kernels from a Python program.

Inspecting Generated Triton Kernels
Save the example as example.py, then run:

bash
TORCH_COMPILE_DEBUG=1 python example.py
You'll see a path to a folder containing torchinductor_<your_username>/output_code.py with generated kernel code:

python
@pointwise(size_hints=[16384], filename=__file__, 
           triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32'}, 
                        'device': 0, 'constants': {}, 'mutated_arg_names': [], 
                        'configs': [AttrsDescriptor(divisible_by_16=(0, 1, 2), equal_to_1=())]})
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, other=0.0)
    tmp1 = tl.cos(tmp0)
    tmp2 = tl.sin(tmp1)
    tl.store(out_ptr0 + (x0 + tl.zeros([XBLOCK], tl.int32)), tmp2, xmask)
Note: The above code snippet is an example. Depending on your hardware, you might see different code generated.

You can verify that fusing cos and sin occurred because both operations are within a single Triton kernel, and temporary variables are held in registers with very fast access.

Using Real Models
ResNet50
python
import torch

model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=True)
opt_model = torch.compile(model, backend="inductor")
opt_model(torch.randn(1, 3, 64, 64))
Available Backends
Run in a REPL:

python
torch.compiler.list_backends()
Try cudagraphs as another backend option.

Using Pretrained Models
HuggingFace Transformers
python
import torch
from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained("bert-base-uncased").to(device="cuda:0")
model = torch.compile(model, backend="inductor")  # Only one line changed

text = "Replace me by any text you'd like."
encoded_input = tokenizer(text, return_tensors='pt').to(device="cuda:0")
output = model(**encoded_input)
Note: If you remove .to(device="cuda:0"), Triton will generate C++ kernels optimized for CPU.

TIMM (PyTorch Image Models)
python
import timm
import torch

model = timm.create_model('resnext101_32x8d', pretrained=True, num_classes=2)
opt_model = torch.compile(model, backend="inductor")
opt_model(torch.randn(64, 3, 7, 7))
Next Steps
After understanding the basics of torch.compile:

torch.compile tutorial on training

torch.compiler API reference

Fine-grained tracing with TorchDynamo

Non-strict Tracing Programming Model
Summary
Non-strict tracing is a way to trace Python code that is less strict than Dynamo, but may result in silent incorrectness.

Non-strict tracing runs a Python function and uses Python and PyTorch's operator overloading capabilities to record what Tensor operations occurred during execution into a trace.

A function is non-strict traceable if it complies with some constraints: the function is pure and does not directly manipulate Tensor.data_ptr().

Non-strict tracing may specialize on certain variables and treat them as constants, baking the values into the trace.

Using make_fx
make_fx is the main entrypoint for non-strict tracing:

python
from torch.fx.experimental.proxy_tensor import make_fx

def f(x):
    if x.shape[0] > 2:
        return x ** 2 / 6
    else:
        return x * 3

x = torch.randn(3)
gm = make_fx(f, tracing_mode="fake")(x)
gm.print_readable()
Strict vs Non-Strict Tracing
Feature	Non-Strict Tracing	Dynamo (Strict) Tracing
Safety	Unsafe - may have different semantics	Safe - same semantics as Python
Method	Runs Python function, records operations	Bytecode analysis
Use case	Internal (make_fx, AOTDispatcher)	User-facing torch.compile
Pure Functions Requirement
A pure function must have:

Property	Description
Determinism	Same inputs → same output
No side effects	No external state modification or I/O
Explicit input/output	All inputs via parameters, all outputs returned
Example 1: Global Variable Access (Impure)
python
var = torch.tensor(1)
def function_with_global_access(y):
    return y + var

x = torch.tensor([0, 1, 2])
gm = make_fx(function_with_global_access, tracing_mode="fake", 
             _allow_non_fake_inputs=True)(x)

# After changing the global, captured graph produces different result
var = torch.tensor(2)
print("Original:", function_with_global_access(x))  # Uses new var
print("Graph:", gm(x))  # Uses old var from capture time
Fixed version - make var an explicit input:

python
def function_fixed(y, var):
    return y + var

var = torch.tensor(3)
gm = make_fx(function_fixed, tracing_mode="fake")(x, var)
Example 2: Side Effect (Printing)
python
def function_with_side_effect(y):
    print(y)  # Side effect!

x = torch.tensor([0, 1, 2])
gm = make_fx(function_with_side_effect, tracing_mode="fake")(x)
# The graph does NOT store the print statement
Example 3: Input List Mutation
python
lst = []
def function_with_input_list_mutation(lst):
    val = lst.pop()  # Mutates input!
    return val

# Each call shrinks the list
lst = [x, y]
function_with_input_list_mutation(lst)
print("len(lst) after one call", len(lst))  # 1

# With Non-strict Tracing, list shrinks during capture but not during graph execution
No Direct data_ptr Manipulation
python
import ctypes

def function_with_data_ptr(tensor):
    ptr = tensor.data_ptr()
    ctypes_ptr = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int32))
    ctypes_ptr.contents.value += 1
    return tensor

# This will FAIL
make_fx(function_with_data_ptr, tracing_mode="fake")(tensor)
Specialization and Constants
All non-Tensor variables are treated as constant:

python
def f(x, y):
    return x + y

x = torch.tensor([0, 1, 2])
y = 3.14
gm = make_fx(f, tracing_mode="fake")(x, y)
gm.print_readable()  # 3.14 is a constant in the graph
Non-strict tracing also specializes on:

Properties of input Tensors (e.g., x.shape[0] > 2)

Variables not directly passed into the function

Draft Export
Warning: This feature is not meant for production. It is a tool for debugging torch.export tracing errors.

What It Does
draft_export consistently produces a graph even with potential soundness issues and generates a report listing all issues encountered.

Errors It Catches
Guard on data-dependent errors

Constraint violation errors

Missing fake kernels

Incorrectly written fake kernels

How It Works
Normal export converts inputs to FakeTensors

When issues occur, draft_export uses real tensor tracing

For every operation on a fake tensor, it also runs the operator on stored real tensors

Runtime asserts are added to the graph

For custom operators without fake kernels, it generates profiles

Basic Usage
python
class M(torch.nn.Module):
    def forward(self, x, y, z):
        res = torch.ops.mylib.foo2(x, y)
        a = res.item()
        a = -a
        a = a // 3
        a = a + 5
        z = torch.cat([z, z])
        torch._check_is_size(a)
        torch._check(a < z.shape[0])
        return z[:a]

inp = (torch.tensor(3), torch.tensor(4), torch.ones(3, 3))

# Instead of torch.export.export()
ep = torch.export.draft_export(M(), inp)
Debugging with tlparse
bash
tlparse /tmp/export_*/dedicated_log_*.log --export
Or view errors in Python:

python
print(ep._report)
The Returned ExportedProgram
Guaranteed to work for the example inputs

Specializes on the code path taken during export

Adds runtime assertions for guards

Generating Fake Kernels
python
ep = draft_export(M(), (torch.ones(3, 4), torch.ones(3, 4)))

with torch._library.fake_profile.unsafe_generate_fake_kernels(ep._report.op_profiles):
    decomp = ep.run_decompositions()

# Save the profile
save_op_profiles(ep._report.op_profiles, "op_profile.yaml")
Operator Profile Example
python
"mylib.foo.default": {
    OpProfile(
        args_profile=(
            TensorMetadata(rank=2, dtype=torch.float32, device=torch.device("cpu")),
            TensorMetadata(rank=2, dtype=torch.float32, device=torch.device("cpu")),
        ),
        out_profile=TensorMetadata(rank=2, dtype=torch.float32, device=torch.device("cpu")),
    )
}
This profile says: for 2 input tensors of rank 2, dtype float32, device cpu, return one tensor of rank 2, dtype float32, device cpu.

Where to Go From Here
After creating an ExportedProgram with draft_export:

Use AOTInductor to optimize performance

Produce a runnable artifact for deployment

Use the report to fix torch.export errors

The Zero-One Specialization Problem
What It Is
In torch.compile, we specialize automatically on inputs with sizes 0 or 1 and assume remaining inputs cannot be 0 or 1.

Why It Happens
This simplifies:

Contiguity checks

Broadcasting checks

Avoiding extra guards

The Problem
This causes issues for sparse models with tensors of size 0, 1, or 2.

Example: Hand tracking where dimension size N = 0, 1, or 2 may lead to different graph behaviors. Simply hoping the N > 2 model generalizes can expose soundness issues.

Key Insight
While it's possible to stop specializing on 0/1 upfront, normal PyTorch code often reintroduces 0/1 guards because many conditions check for values being 0 or 1.

See Also
Dynamic shapes documentation

torch.export documentation

What is a specialization

Backed vs Unbacked SymInts

Summary: Module #3
Section	Key Topics
Getting Started	Basic compile example, fusion optimization, CUDA graphs, Triton kernels
Real Models	ResNet50, HuggingFace Transformers, TIMM
Non-Strict Tracing	make_fx, pure functions, specialization, data_ptr restriction
Draft Export	Debugging export errors, fake kernel generation, tlparse
Zero-One Specialization	Automatic specialization, sparse model issues

📁 Module 4: torch.export API Reference & Programming Model
File: 04_torch_export_api_and_programming_model.md

markdown
# torch.export API Reference & Programming Model

## torch.export API Reference

### Core Functions

| Function | Description |
|----------|-------------|
| `torch.export.export` | Main export function - captures graph from model |
| `torch.export.save` | Save exported program to disk |
| `torch.export.load` | Load exported program from disk |
| `torch.export.draft_export` | Debug version that always produces a graph |
| `torch.export.register_dataclass` | Register dataclass as PyTree for export |

### Core Class: ExportedProgram

The main output container with methods for:
- Graph inspection
- Module unflattening
- Decomposition
- Serialization

### Dynamic Shapes Module

| Class/Function | Description |
|----------------|-------------|
| `Dim` | Define dynamic dimensions |
| `ShapesCollection` | Collection of dynamic shape specifications |
| `AdditionalInputs` | Extra inputs for dynamic shapes |
| `refine_dynamic_shapes_from_suggested_fixes` | Auto-fix shape constraints |

### PT2 Archive

Functions for packaging exported programs:
- `package_pt2` - Package for deployment
- `load_pt2` - Load packaged program

### Submodules

| Module | Purpose |
|--------|---------|
| `torch.export.unflatten` | Restore module hierarchy from flattened graph |
| `torch.export.decomp_utils` | Operator decomposition utilities |
| `torch.export.experimental` | Experimental features |
| `torch.export.passes` | Graph optimization passes |
| `torch.export.custom_ops` | Custom operator support |
| `torch.export.custom_obj` | Custom object serialization |
| `torch.export.graph_signature` | Input/output signature metadata |

---

## torch.export Programming Model

### Basics of Tracing

`torch.export.export` captures a graph by:
1. Tracing execution on "example" inputs
2. Recording PyTorch operations along the traced path
3. Capturing conditions that guard correctness

The basic output is a single graph of PyTorch operations with associated metadata.

### Strict vs Non-Strict Tracing

| Mode | Method | Pros | Cons |
|------|--------|------|------|
| **Non-Strict** | Normal Python interpreter with fake Tensors | Supports all Python features | Fewer guarantees |
| **Strict** | TorchDynamo bytecode analysis | Additional Python-level safety | Some Python features unsupported |

> **Recommendation:** Use **non-strict mode** (soon to be default)

### Static vs Dynamic Values

#### Static Values

A **static** value is fixed at export time and cannot change between executions.

```python
import torch

class MyMod(torch.nn.Module):
    def forward(self, x, y):
        z = y + 7
        return x + z

m = torch.export.export(MyMod(), (torch.randn(1), 3))
print(m.graph_module.code)
Output:

python
def forward(self, arg0_1, arg1_1):
    add = torch.ops.aten.add.Tensor(arg0_1, 10)
    return (add,)
Here, y=3 is static and gets burned in as constant 10.

Dynamic Values
A dynamic value can change from run to run - behaves like a normal function argument.

Which Values Are Static vs Dynamic?
Type	Status
Tensor data	Dynamic
Tensor shapes	Static by default (can override with dynamic_shapes)
Tensor device/dtype	Static
Python primitives (int, float, bool, str, None)	Static
Container structure (list length, dict keys)	Static
Container elements	Recursive rules
Input Types
Supported by default:

Tensor

Python primitives (int, float, bool, str, None)

Python containers (list, tuple, dict, namedtuple)

Custom Input Types (PyTree)
Register custom classes as PyTrees:

python
from dataclasses import dataclass

@dataclass
class Input:
    f: torch.Tensor
    p: torch.Tensor

import torch.utils._pytree as pytree
pytree.register_dataclass(Input)

class M(torch.nn.Module):
    def forward(self, x: Input):
        return x.f + 1

torch.export.export(M(), (Input(f=torch.ones(10, 4), p=torch.zeros(10, 4)),))
Optional Inputs
Optional inputs are specialized to their default values:

python
class M(torch.nn.Module):
    def forward(self, x, y=None):
        if y is not None:
            return y * x
        return x + x

# With y passed → graph includes multiplication
ep = torch.export.export(M(), (torch.randn(3, 3), torch.randn(3, 3)))

# Without y → graph includes addition only
ep = torch.export.export(M(), (torch.randn(3, 3),))
Control Flow
Static Control Flow
Python control flow over static values works transparently:

if statements: only the traced branch is captured

Loops: unrolled in the graph

Dynamic Control Flow
Shape-Dependent:

Condition depends on dynamic shape

Concrete value known during tracing

Emit guard and continue

Data-Dependent:

Must use explicit PyTorch operators

Cannot use Python if/else

python
# ❌ Wrong - data-dependent if
class M_old(torch.nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x.sin()
        else:
            return x.cos()

# ✅ Correct - using torch.cond
class M_new(torch.nn.Module):
    def forward(self, x):
        return torch.cond(
            pred=x.sum() > 0,
            true_fn=lambda x: x.sin(),
            false_fn=lambda x: x.cos(),
            operands=(x,),
        )
Special Case: Data-Dependent Dynamic Shapes
When condition involves torch.nonzero() output shape:

python
# ❌ Won't work - nz.shape[0] depends on data
class M_old(torch.nn.Module):
    def forward(self, x):
        nz = x.nonzero()
        if nz.shape[0] > 0:
            return x.sin()
        else:
            return x.cos()

# ✅ Add assertion to guide tracing
class M_new(torch.nn.Module):
    def forward(self, x):
        nz = x.nonzero()
        torch._check(nz.shape[0] > 0)  # Assertion for compiler
        if nz.shape[0] > 0:
            return x.sin()
        else:
            return x.cos()
Symbolic Shapes
Key Concepts
Concept	Description
Symbol	Variable representing a dynamic Tensor shape
Backed dynamic	Concrete value known from example inputs
Unbacked dynamic	Depends on input data, unknown concrete value
Shape Propagation
text
Input shapes (backed symbols)
        ↓
Operator fake implementation
        ↓
Output shape expression
        ↓
Either backed (if only shape-dependent) or unbacked (if data-dependent)
Fake Implementations
Each operator needs a "meta" implementation for tracing:

python
def meta_index_select(self, dim, index):
    result_size = list(self.size())
    if self.dim() > 0:
        result_size[dim] = index.numel()
    return self.new_empty(result_size)
Guards and Assertions
Guard Type	Handling
Backed dynamic shapes	Convert to conditions on input shapes
Unbacked dynamic shapes	Convert to inline runtime assertions
Custom Operators
Define custom operators with fake implementations:

python
@torch.library.custom_op("mylib::sin", mutates_args=())
def sin(x: Tensor) -> Tensor:
    x_np = x.numpy()
    y_np = np.sin(x_np)
    return torch.from_numpy(y_np)

@torch.library.register_fake("mylib::sin")
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)
Data-Dependent Custom Operator
python
@torch.library.register_fake("mylib::custom_nonzero")
def _(x):
    nnz = torch.library.get_ctx().new_dynamic_size()  # Unbacked!
    shape = [nnz, x.dim()]
    return x.new_empty(shape, dtype=torch.int64)
Module State Rules
State Type	Can Read?	Can Update?	Notes
Static regular attribute (primitive)	✅	✅	Values burned into graph
Dynamic regular attribute (Tensor)	✅	❌	Must be buffer instead
Buffer	✅	✅	In-place or assignment
Parameter	✅	❌	Use torch.no_grad
Access Rules
All module states must be initialized before access

Reading is always permitted

Static regular attributes can be updated (values burned in)

Dynamic regular attributes (Tensors) cannot be updated - must be buffers

Parameters cannot be updated during export

Effects of Functionalization
Any dynamic module state that is read and/or updated is "lifted" as:

Inputs to the generated code (if read)

Outputs from the generated code (if updated)

The exported program stores:

Initial values of parameters and buffers

Constant values of other Tensor attributes

Summary: Module #4
Section	Key Topics
API Reference	export, save, load, draft_export, ExportedProgram
Dynamic Shapes	Dim, ShapesCollection, shape refinement
Programming Model	Tracing basics, strict vs non-strict
Static vs Dynamic	Value classification, specialization
Control Flow	Static, shape-dependent, data-dependent
Symbolic Shapes	Backed vs unbacked, symbols, guards
Custom Operators	Fake implementations, data-dependent shapes
Module State	Parameters, buffers, update rules
Quick Reference Card
Most Used APIs
python
# Basic export
ep = torch.export.export(model, example_inputs)

# With dynamic shapes
ep = torch.export.export(model, example_inputs, dynamic_shapes=dynamic_spec)

# Debug export
ep = torch.export.draft_export(model, example_inputs)

# Save/load
torch.export.save(ep, "model.pt2")
loaded = torch.export.load("model.pt2")
Control Flow Operators
python
# Conditional
torch.cond(pred, true_fn, false_fn, operands)

# Map (loop over sequence)
torch.map(fn, operands)

# Check assertion
torch._check(condition)

📁 Module 5: Draft Export & Joint with Descriptors
File: 05_draft_export_and_joint_descriptors.md

markdown
# Draft Export & Joint with Descriptors

## Draft Export

> **Warning:** This feature is not meant to be used in production. It is designed as a tool for debugging `torch.export` tracing errors.

### What Is Draft Export?

`draft_export` is a version of export that:
- **Always** produces a graph, even with potential soundness issues
- Generates a report listing all issues encountered
- For custom operators without fake kernels, generates profiles to auto-create fake kernels

### The Problem It Solves

Have you ever tried to export a model only to encounter:
1. A data-dependent issue → fix it
2. A missing fake kernel problem → fix it
3. Another data-dependent issue → frustration

`draft_export` gives you a graph immediately and lists ALL issues in one report.

### Errors It Catches

| Error Type | Description |
|------------|-------------|
| Guard on data-dependent errors | Conditions that can't be evaluated during tracing |
| Constraint violation errors | Dynamic shape constraints not satisfied |
| Missing fake kernels | Custom operators without meta implementations |
| Incorrectly written fake kernels | Fake kernels that don't match eager behavior |

### How It Works

#### Normal Export (Problematic)
Example inputs → FakeTensors → Trace operations
↓
Hit data-dependent guard?
↓
ERROR ❌

text

#### Draft Export (Solution)
Example inputs → FakeTensors + Store real tensors
↓
Trace operations
↓
Hit problematic guard?
↓
Use real tensor value to evaluate
↓
Add runtime assert to graph
↓
Continue tracing ✅

text

### Key Mechanism: Real Tensor Tracing

As we trace with fake tensors, `draft_export` also runs operators on **stored real tensors** from example inputs:

| Problem | Solution |
|---------|----------|
| Can't evaluate `u0 >= 0` | Use real tensor value |
| Missing fake kernel | Run real kernel, return fake tensor with unbacked shapes |
| Incorrect fake kernel | Compare with real output, generate correct fake kernel |

### Basic Usage

#### Problematic Code

```python
class M(torch.nn.Module):
    def forward(self, x, y, z):
        res = torch.ops.mylib.foo2(x, y)  # Missing fake kernel!

        a = res.item()
        a = -a
        a = a // 3
        a = a + 5

        z = torch.cat([z, z])

        torch._check_is_size(a)
        torch._check(a < z.shape[0])

        return z[:a]

inp = (torch.tensor(3), torch.tensor(4), torch.ones(3, 3))

# This will FAIL
ep = torch.export.export(M(), inp)
Fixed with Draft Export
python
# This will SUCCEED (always produces a graph)
ep = torch.export.draft_export(M(), inp)
Debugging with tlparse
After running draft_export, you'll see:

text
#########################################################################################
WARNING: 2 issue(s) found during export, and it was not able to soundly produce a graph.
To view the report of failures in an html page, please run the command:
    `tlparse /tmp/export_angelayi/dedicated_log_torch_trace_axpofwe2.log --export`
Or, you can view the errors in python by inspecting `print(ep._report)`.
########################################################################################
View Errors in Python
python
print(ep._report)  # View all issues
Generate HTML Report
bash
tlparse /path/to/logfile.log --export
The HTML report includes:

Stacktrace of each error

List of local variables and their shapes

Information about how the guard was created

The Returned ExportedProgram
Guarantees:

Runnable for the example inputs

Returns correct results for at least the example inputs

Specialization Behavior:

Specializes on the code path taken during export

Adds runtime assertions for guards

Will fail if inputs violate assumed guards

Comparison with torch.jit.trace:

Feature	torch.jit.trace	draft_export
Branch specialization	Silent	Explicit with asserts
Safety	Unsound	More sound
Debugging	Poor	Rich reports
Generating Fake Kernels
Problem
After draft_export, custom operators still lack fake implementations. Retracing will fail.

Solution: Operator Profiles
draft_export generates operator profiles stored in ep._report.op_profiles.

Workflow
python
class M(torch.nn.Module):
    def forward(self, a, b):
        res = torch.ops.mylib.foo(a, b)  # no fake impl
        return res

# Step 1: Run draft_export
ep = draft_export(M(), (torch.ones(3, 4), torch.ones(3, 4)))

# Step 2: Generate fake kernels from profiles
with torch._library.fake_profile.unsafe_generate_fake_kernels(ep._report.op_profiles):
    decomp = ep.run_decompositions()

# Step 3: Test with new inputs
new_inp = (torch.ones(2, 3, 4), torch.ones(2, 3, 4))

# Step 4: Save profile for future use
save_op_profiles(ep._report.op_profiles, "op_profile.yaml")

# Step 5: Load profile later
loaded_op_profile = load_op_profiles("op_profile.yaml")
Operator Profile Example
python
"mylib.foo.default": {
    OpProfile(
        args_profile=(
            TensorMetadata(
                rank=2,
                dtype=torch.float32,
                device=torch.device("cpu"),
                layout=torch.strided,
            ),
            TensorMetadata(
                rank=2,
                dtype=torch.float32,
                device=torch.device("cpu"),
                layout=torch.strided,
            ),
        ),
        out_profile=TensorMetadata(
            rank=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            layout=torch.strided,
        ),
    )
}
What this profile says:

2 input tensors of rank 2

dtype torch.float32

device cpu

Returns 1 tensor of rank 2, dtype float32, device cpu

Supporting Multiple Input Types
If the operator supports other input ranks:

python
# Option 1: Manually add to profile
"mylib.foo.default": {
    OpProfile(...),  # rank 2
    OpProfile(...),  # rank 3
    OpProfile(...),  # rank 4
}

# Option 2: Rerun draft_export with different inputs
ep = draft_export(M(), (torch.ones(3, 4, 5), torch.ones(3, 4, 5)))
# New profile for rank 3 will be added
Where to Go From Here
After creating an ExportedProgram with draft_export:

Optimize: Use AOTInductor for performance

Deploy: Produce runnable artifact

Fix: Use report to fix original torch.export errors

Joint with Descriptors
Overview
Joint with descriptors is an experimental API for exporting a traced joint graph that supports all of torch.compile's features in full generality.

After processing, it can be converted back into a differentiable callable that executes normally.

Use Case: Autoparallel
Used to implement autoparallel - a system that takes a model and reshards inputs and parameters to create a distributed SPMD (Single Program Multiple Data) program.

Key Functions
python
from torch._functorch.aot_autograd import (
    aot_export_joint_with_descriptors,
    aot_compile_joint_with_descriptors
)
Function	Description
aot_export_joint_with_descriptors	Export joint graph with descriptors
aot_compile_joint_with_descriptors	Compile joint graph with descriptors
Descriptor Types
Descriptors classify different types of inputs and outputs in the joint graph:

Input Descriptors
Descriptor	Purpose
AOTInput	Base input class
ParamAOTInput	Model parameters
BufferAOTInput	Model buffers
PlainAOTInput	Regular tensor inputs
SubclassGetAttrAOTInput	Subclass attribute access
SubclassSizeAOTInput	Subclass size query
SubclassStrideAOTInput	Subclass stride query
SyntheticBaseAOTInput	Synthetic/special inputs
ViewBaseAOTInput	View operations
BackwardTokenAOTInput	Backward pass tokens
PhiloxForwardSeedAOTInput	RNG seed (forward)
PhiloxForwardBaseOffsetAOTInput	RNG offset (forward)
PhiloxBackwardSeedAOTInput	RNG seed (backward)
PhiloxBackwardBaseOffsetAOTInput	RNG offset (backward)
Output Descriptors
Descriptor	Purpose
AOTOutput	Base output class
PlainAOTOutput	Regular tensor output
GradAOTOutput	Gradient output
InputMutationAOTOutput	Mutated input output
SavedForBackwardsAOTOutput	Saved tensors for backward
IntermediateBaseAOTOutput	Intermediate values
DummyAOTOutput	Placeholder output
PhiloxUpdatedForwardOffsetAOTOutput	Updated RNG offset (forward)
PhiloxUpdatedBackwardOffsetAOTOutput	Updated RNG offset (backward)
SubclassGetAttrAOTOutput	Subclass attribute output
SubclassSizeAOTOutput	Subclass size output
SubclassStrideAOTOutput	Subclass stride output
FX Utilities
python
from torch._functorch._aot_autograd.fx_utils import (
    # Various utilities for working with FX graphs
)
When to Use Joint with Descriptors
Implementing custom distributed strategies

Advanced model parallelism

Debugging AOT (Ahead-Of-Time) compilation

Building custom compiler passes

Summary: Module #5
Section	Key Topics
Draft Export	Debugging export errors, real tensor tracing, tlparse reports
Fake Kernel Generation	Operator profiles, unsafe_generate_fake_kernels, supporting multiple ranks
Joint with Descriptors	Experimental API, autoparallel, AOT export/compile
Descriptor Types	Input/output classification for joint graphs
Quick Reference
Draft Export Commands
python
# Basic usage
ep = torch.export.draft_export(model, example_inputs)

# View errors
print(ep._report)

# Generate fake kernels
with torch._library.fake_profile.unsafe_generate_fake_kernels(ep._report.op_profiles):
    decomp = ep.run_decompositions()

# Save/load profiles
save_op_profiles(ep._report.op_profiles, "profile.yaml")
loaded = load_op_profiles("profile.yaml")
Debugging with tlparse
bash
# Generate HTML report
tlparse /path/to/log.log --export

# Install tlparse
pip install tlparse
When to Use Each Tool
Tool	Use Case
torch.export.export	Production - clean models
torch.export.draft_export	Debugging - problematic models
aot_export_joint_with_descriptors	Advanced - custom distributed strategies

📁 Module 6: PyTorch Main Components & CUDA Semantics
File: 06_pytorch_main_components_and_cuda.md

markdown
# PyTorch Main Components & CUDA Semantics

## PyTorch Documentation Overview

PyTorch is an optimized tensor library for deep learning using GPUs and CPUs.

### Release Status Classification

| Status | Description |
|--------|-------------|
| **Stable (API-Stable)** | Maintained long-term, no major performance limitations or documentation gaps. Backwards compatibility expected (breaking changes announced one release ahead). |
| **Unstable (API-Unstable)** | Under active development. APIs may change based on user feedback, performance improvements, or incomplete operator coverage. |

---

## PyTorch Main Components

### Four Basic Components

| Component | Description |
|-----------|-------------|
| **Tensors** | N-dimensional arrays - fundamental data structure. Support automatic differentiation, hardware acceleration, and comprehensive math operations API. |
| **Autograd** | Automatic differentiation engine. Tracks operations on tensors, builds computational graph dynamically, computes gradients. |
| **Neural Network API** | Modular framework with pre-defined layers, activation functions, and loss functions. `nn.Module` base class provides clean interface for custom architectures. |
| **DataLoaders** | Efficient data handling with batching, shuffling, and parallel loading. Abstracts data preprocessing and iteration. |

### PyTorch Compiler

Suite of tools that optimize model execution and reduce resource requirements.

---

## CUDA Semantics

### Device Management

`torch.cuda` manages CUDA operations and tracks the currently selected GPU.

```python
import torch

cuda = torch.device('cuda')      # Default CUDA device
cuda0 = torch.device('cuda:0')   # GPU 0
cuda2 = torch.device('cuda:2')   # GPU 2 (0-indexed)

# Allocate on specific device
x = torch.tensor([1., 2.], device=cuda0)
y = torch.tensor([1., 2.]).cuda()

# Context manager for device selection
with torch.cuda.device(1):
    a = torch.tensor([1., 2.], device=cuda)
    b = torch.tensor([1., 2.]).cuda()
    c = a + b  # Result on GPU 1
    
    # Specify device within context
    d = torch.randn(2, device=cuda2)
    e = torch.randn(2).to(cuda2)
    f = torch.randn(2).cuda(cuda2)
Cross-GPU Operations
Not allowed by default (except copy_, to, cuda). Enable peer-to-peer memory access for cross-GPU ops.

TensorFloat-32 (TF32) on Ampere+ Devices
New API (PyTorch 2.9+)
python
# Set precision per backend and operator
torch.backends.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.backends.cudnn.fp32_precision = "ieee"
torch.backends.cudnn.conv.fp32_precision = "tf32"
torch.backends.cudnn.rnn.fp32_precision = "tf32"
Options:

ieee - Use FP32 as internal computation precision

tf32 - Allow TF32 as internal computation precision

Override Examples
python
# Override generic setting for specific operator
torch.backends.cudnn.fp32_precision = "tf32"
torch.backends.cudnn.conv.fp32_precision = "ieee"

# Override for specific backend
torch.backends.fp32_precision = "tf32"
torch.backends.cudnn.fp32_precision = "ieee"
Legacy API (Deprecated)
python
# Controls matmul TF32 (default: False in PyTorch 1.12+)
torch.backends.cuda.matmul.allow_tf32 = True

# Controls cuDNN TF32 (default: True)
torch.backends.cudnn.allow_tf32 = True
TF32 Performance Example (A100)
python
a_full = torch.randn(10240, 10240, dtype=torch.double, device='cuda')
b_full = torch.randn(10240, 10240, dtype=torch.double, device='cuda')
ab_full = a_full @ b_full
mean = ab_full.abs().mean()  # 80.7277

a = a_full.float()
b = b_full.float()

# With TF32 (7x faster)
torch.backends.cuda.matmul.allow_tf32 = True
ab_tf32 = a @ b  # 0.016s on GA100
error = (ab_tf32 - ab_full).abs().max()  # 0.1747

# Without TF32
torch.backends.cuda.matmul.allow_tf32 = False
ab_fp32 = a @ b  # 0.11s on GA100
error = (ab_fp32 - ab_full).abs().max()  # 0.0031
Results:

TF32 enabled: ~7x faster, ~2 orders of magnitude larger relative error

Disable TF32 for full FP32 precision

C++ Configuration
cpp
at::globalContext().setAllowTF32CuBLAS(false);
at::globalContext().setAllowTF32CuDNN(false);
Reduced Precision Reduction
FP16 GEMMs
python
# Enable reduced precision (default behavior)
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

# Disable for full precision
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
Performance impact on V100: Up to 2x faster with reduced precision for large k dimensions.

BF16 GEMMs
python
# Disable if numerical instability occurs
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
C++ Configuration
cpp
at::globalContext().setAllowFP16ReductionCuBLAS(false);
at::globalContext().setAllowBF16ReductionCuBLAS(true);
Full FP16 Accumulation
For GPUs with compute capability 7.0 (Volta) or newer:

python
# Enable full FP16 accumulation (increased performance, lower precision)
torch.backends.cuda.matmul.allow_fp16_accumulation = True
cpp
at::globalContext().setAllowFP16AccumulationCuBLAS(true);
Asynchronous Execution
GPU operations are asynchronous by default - enqueued but not necessarily executed immediately.

Forcing Synchronous Execution
bash
CUDA_LAUNCH_BLOCKING=1
Accurate Timing with Events
python
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)
start_event.record()

# Run operations here

end_event.record()
torch.cuda.synchronize()  # Wait for events to be recorded
elapsed_time_ms = start_event.elapsed_time(end_event)
CUDA Streams
Linear sequence of execution per device. Default stream per device.

Incorrect (race condition):

python
s = torch.cuda.Stream()
A = torch.empty((100, 100), device='cuda').normal_(0.0, 1.0)
with torch.cuda.stream(s):
    B = torch.sum(A)  # May start before normal_() finishes!
Correct with synchronization:

python
s = torch.cuda.Stream()
A = torch.empty((100, 100), device='cuda').normal_(0.0, 1.0)
s.wait_stream(torch.cuda.default_stream('cuda'))
with torch.cuda.stream(s):
    B = torch.sum(A)
A.record_stream(s)  # Prevent premature deallocation
Backward Pass Stream Semantics
Each backward CUDA op runs on the same stream used for its corresponding forward op.

python
s = torch.cuda.Stream()

# Safe - grads used in same stream context
with torch.cuda.stream(s):
    loss.backward()
    use_grads

# Unsafe - different contexts without sync
with torch.cuda.stream(s):
    loss.backward()
use_grads

# Safe with synchronization
with torch.cuda.stream(s):
    loss.backward()
torch.cuda.current_stream().wait_stream(s)
use_grads
Memory Management
PyTorch uses a caching memory allocator for fast allocations without device synchronization.

Monitoring Memory
Function	What It Measures
torch.cuda.memory_allocated()	Memory occupied by tensors
torch.cuda.max_memory_allocated()	Peak tensor memory
torch.cuda.memory_reserved()	Total memory managed by allocator
torch.cuda.max_memory_reserved()	Peak reserved memory
torch.cuda.empty_cache()	Release unused cached memory
PYTORCH_ALLOC_CONF Options
bash
PYTORCH_ALLOC_CONF=<option>:<value>,<option2>:<value2>...
Option	Description	Default
backend	native or cudaMallocAsync (CUDA 11.4+)	native
large_segment_size_mb	Size of large blocks (MB)	20 MB
max_split_size_mb	Prevent splitting blocks larger than this (MB)	unlimited
garbage_collection_threshold	Reclaim memory when usage exceeds threshold (0-1)	1.0
expandable_segments	Create expandable allocations (experimental)	False
per_process_memory_fraction	Limit memory per process (0-1)	1.0
throw_on_cudamalloc_oom	Throw exception instead of fatal OOM	False
Garbage Collection Example
bash
# Reclaim memory when usage exceeds 80%
PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.8
Memory Fraction Example
bash
# Limit to 95% of available memory
PYTORCH_ALLOC_CONF=per_process_memory_fraction:0.95,throw_on_cudamalloc_oom:True
Pinned Memory Options
Option	Description
pinned_use_cuda_host_register	Use cudaHostRegister instead of cudaHostAlloc
pinned_num_register_threads	Threads for page mapping (default: 1, recommended: 8)
pinned_use_background_threads	Enable background thread for event processing
pinned_reserve_segment_size_mb	Reserve pinned memory segment size (MB)
Debug Memory Errors
bash
# Disable caching for memory checking tools
PYTORCH_NO_CUDA_MEMORY_CACHING=1
AOTInductor Minifier
Purpose
Creates a minimal nn.Module that reproduces AOT Inductor errors for easier debugging.

Usage
python
from torch._inductor import config

# Enable minifier
config.aot_inductor.dump_aoti_minifier = True
# Or use environment variable: DUMP_AOTI_MINIFIER=1

# Your code that causes error
model = Model().to("cuda")
example_inputs = (torch.randn(8, 10).to("cuda"),)
ep = torch.export.export(model, example_inputs)
package_path = torch._inductor.aoti_compile_and_package(ep)
compiled_model = torch._inductor.aoti_load_package(package_path)
result = compiled_model(*example_inputs)
Output
Generates minifier_launcher.py in the debug directory (configurable via torch._dynamo.config.debug_dir_root).

Running the Minifier
bash
python minifier_launcher.py
Successful minification produces repro.py with minimal reproducer.

Example Minified Output
python
# Repro.py after minification
class Repro(torch.nn.Module):
    def forward(self, linear):
        relu = torch.ops.aten.relu.default(linear)
        return (relu,)
Summary: Module #6
Section	Key Topics
Main Components	Tensors, Autograd, NN API, DataLoaders
CUDA Device Management	Device selection, context managers, cross-GPU ops
TF32 on Ampere	Precision control, performance gains, new vs legacy API
Reduced Precision	FP16/BF16 GEMM settings, accumulation control
Asynchronous Execution	Streams, synchronization, backward pass semantics
Memory Management	Caching allocator, monitoring, PYTORCH_ALLOC_CONF
AOTInductor Minifier	Error reproduction, minifier launcher, repro.py
Quick Reference
Common CUDA Operations
python
# Device management
torch.cuda.device_count()
torch.cuda.current_device()
torch.cuda.set_device(0)

# Memory monitoring
torch.cuda.memory_allocated(0)
torch.cuda.memory_reserved(0)
torch.cuda.empty_cache()

# Synchronization
torch.cuda.synchronize()
stream.synchronize()

# Events for timing
event = torch.cuda.Event(enable_timing=True)
event.record()
event.elapsed_time(other_event)

# Streams
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    # operations on this stream
    pass
TF32 Configuration (New API)
python
# Global setting
torch.backends.fp32_precision = "tf32"  # or "ieee"

# Per-backend
torch.backends.cuda.matmul.fp32_precision = "ieee"
torch.backends.cudnn.fp32_precision = "ieee"

# Per-operator
torch.backends.cudnn.conv.fp32_precision = "tf32"

📁 Module 7: Custom CUDA Allocators, cuBLAS Workspaces, cuFFT Cache, CUDA Graphs
File: 07_custom_cuda_allocators_and_graphs.md

markdown
# Custom CUDA Allocators, cuBLAS Workspaces, cuFFT Cache & CUDA Graphs

## Custom Memory Allocators for CUDA

### Basic Custom Allocator in C++

You can define custom allocators as simple functions in C/C++ and compile them as a shared library.

```cpp
#include <sys/types.h>
#include <cuda_runtime_api.h>
#include <iostream>

// Compile with: g++ alloc.cc -o alloc.so -I/usr/local/cuda/include -shared -fPIC

extern "C" {
void* my_malloc(ssize_t size, int device, cudaStream_t stream) {
    void *ptr;
    cudaMalloc(&ptr, size);
    std::cout << "alloc " << ptr << size << std::endl;
    return ptr;
}

void my_free(void* ptr, ssize_t size, int device, cudaStream_t stream) {
    std::cout << "free " << ptr << " " << stream << std::endl;
    cudaFree(ptr);
}
}
Using Custom Allocator in Python
python
import torch

# Load the allocator
new_alloc = torch.cuda.memory.CUDAPluggableAllocator(
    'alloc.so', 'my_malloc', 'my_free'
)

# Swap the current allocator (must be done before any CUDA allocations)
torch.cuda.memory.change_current_allocator(new_alloc)

# Now allocations use the custom allocator
b = torch.zeros(10, device='cuda')
Important Note
change_current_allocator must be called before any CUDA memory allocation:

python
# This will ERROR - already allocated memory
b = torch.zeros(10, device='cuda')
new_alloc = torch.cuda.memory.CUDAPluggableAllocator('alloc.so', 'my_malloc', 'my_free')
torch.cuda.memory.change_current_allocator(new_alloc)  # ❌ Error!
Mixing Different CUDA System Allocators with MemPool
When to Use MemPool Instead
change_current_allocator swaps the allocator for the entire program. Use torch.cuda.MemPool to:

Use multiple allocators in the same program

Keep caching benefits of CUDACachingAllocator

Enable features like NVLink Switch Reductions (NVLS)

Use Cases for Custom Allocators with MemPool
Use Case	Allocator	Benefit
NVLink Switch Reductions	ncclMemAlloc	Reduce contention between compute and communication
Grace CPU memory transfers	cuMemCreate with NUMA	Accelerate all-gather over NVLinks
Out-of-memory prototyping	cudaMallocManaged	Auto memory management (not for production)
Warning: cudaMallocManaged (UVM) is not recommended for DL workloads due to page fault overhead.

Wrapping ncclMemAlloc as Custom Allocator
python
import os
import torch
import torch.distributed as dist
from torch.cuda.memory import CUDAPluggableAllocator
from torch.distributed.distributed_c10d import _get_default_group
from torch.utils import cpp_extension

# Create allocator source
nccl_allocator_source = """
#include <nccl.h>
#include <iostream>
extern "C" {

void* nccl_alloc_plug(size_t size, int device, void* stream) {
    std::cout << "Using ncclMemAlloc" << std::endl;
    void* ptr;
    ncclResult_t err = ncclMemAlloc(&ptr, size);
    return ptr;
}

void nccl_free_plug(void* ptr, size_t size, int device, void* stream) {
    std::cout << "Using ncclMemFree" << std::endl;
    ncclResult_t err = ncclMemFree(ptr);
}

}
"""

# Compile and load
nccl_allocator_libname = "nccl_allocator"
nccl_allocator = torch.utils.cpp_extension.load_inline(
    name=nccl_allocator_libname,
    cpp_sources=nccl_allocator_source,
    with_cuda=True,
    extra_ldflags=["-lnccl"],
    verbose=True,
    is_python_module=False,
    build_directory="./",
)

allocator = CUDAPluggableAllocator(
    f"./{nccl_allocator_libname}.so", 
    "nccl_alloc_plug", 
    "nccl_free_plug"
).allocator()
Creating and Using a Memory Pool
python
# Create memory pool with custom allocator
pool = torch.cuda.MemPool(allocator)

# Allocate tensors into the pool
with torch.cuda.use_mem_pool(pool):
    tensor = torch.arange(1024 * 1024 * 2, device=device)
    print(f"tensor ptr on rank {rank} is {hex(tensor.data_ptr())}")

# Register pool with NCCL for NVLS reductions
backend.register_mem_pool(pool)

# Collective uses Zero Copy NVLS
dist.all_reduce(tensor[0:4])
torch.cuda.synchronize()
print(tensor[0:4])

# Deregister when done
backend.deregister_mem_pool(pool)
Memory Reclamation
python
# Delete tensors first
del tensor

# Delete pool - automatically calls empty_cache()
del pool
use_on_oom Option
python
# Create pool that can be used as fallback when OOM occurs
pool = torch.cuda.MemPool(allocator, use_on_oom=True)

with torch.cuda.use_mem_pool(pool):
    a = torch.randn(40 * 1024 * 1024, dtype=torch.uint8, device="cuda")
del a

# This allocation will use pool's memory to avoid OOM
b = torch.randn(40 * 1024 * 1024, dtype=torch.uint8, device="cuda")
Debugging with use_count and snapshot
python
pool = torch.cuda.MemPool(allocator)

# Should be 1 (MemPool object holds reference)
assert pool.use_count() == 1

with torch.cuda.use_mem_pool(pool):
    # use_mem_pool holds another reference
    assert pool.use_count() == 2
    
    out_0 = torch.randn(nelem_1mb, device="cuda")
    
    # Check segments in pool
    assert len(pool.snapshot()) == 1
    
    out_1 = torch.randn(nelem_1mb, device="cuda")
    # Still 1 segment (fits in existing buffer)
    assert len(pool.snapshot()) == 1
    
    out_2 = torch.randn(nelem_1mb, device="cuda")
    # Now 2 segments (new buffer created)
    assert len(pool.snapshot()) == 2

# Back to 1 reference
assert pool.use_count() == 1
Important Notes on MemPool
Note	Description
Reference counting	Pool stays alive as long as tensors or context managers hold references
expandable_segments	Not currently supported
NVLS requirements	NCCL has specific alignment requirements that may fail in dynamic workloads
Memory overhead	Allocators like ncclMemAlloc may use more memory due to alignment
Tuning NVLink Performance on H100/H200
The Problem
Physical memory layout can affect NVLink performance. Communication kernels may issue unbalanced NVLink read/write operations:

text
_________________________________  _________________________________      _________________________________
| Warp 0 Reading | No-reading |  | Warp 1 Reading | No-reading |  ...  Warp N Reading | No-reading |
_________________________________  _________________________________      _________________________________
<----------------------------->
        Stride size
Solution: Custom Allocator with Memory Swizzling
A custom allocator can maintain contiguous virtual addresses while strategically arranging physical memory mapping (shuffling).

cpp
struct CustomAllocInfo {
    void** devPtr;      // Usable virtual memory address
    CUdeviceptr dptr;
    size_t totalSize;   // Total allocated size
    size_t padded_size;
    int device_id;
    std::vector<CUmemGenericAllocationHandle> handles;
};

cudaError_t customCudaMalloc(CustomAllocInfo* info) {
    // Setup allocation properties
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = info->device_id;
    
    // Get granularity and calculate padded size
    size_t granularity;
    cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    size_t padded_size = ROUND_UP(totalSize, granularity);
    
    // Reserve virtual address space
    cuMemAddressReserve(&dptr, padded_size, 0ULL, 0ULL, 0ULL);
    
    const int shift_size = 2;
    for (size_t i = 0; i < iteration_count; i += shift_size) {
        // Create physical allocations
        CUmemGenericAllocationHandle allocHandle[shift_size];
        for (int shift = 0; shift < shift_size && i+shift < iteration_count; shift++) {
            cuMemCreate(&allocHandle[shift], iter_granularity, &prop, 0);
        }
        
        // Map with swizzling (shift -> (shift+1)%shift_size)
        for (int shift = 0; shift < shift_size && i+shift < iteration_count; shift++) {
            cuMemMap(dptr + (i+shift) * iter_granularity, 
                     iter_granularity, 0, 
                     allocHandle[(shift+1)%shift_size], 0);
            
            // Enable access for all GPUs
            setupMultiGPUAccess(dptr + (i+shift) * iter_granularity, 
                               iter_granularity, 
                               {0, 1, 2, 3, 4, 5, 6, 7});
        }
        
        // Optional: allocate redundant pages to further break physical access pattern
        CUmemGenericAllocationHandle allocHandle_redundant;
        cuMemCreate(&allocHandle_redundant, granularity, &prop, 0);
    }
    
    return cudaSuccess;
}

void customCudaFree(CustomAllocInfo* info) {
    cuMemUnmap(info->dptr, info->padded_size);
    for (auto handle : info->handles) {
        cuMemRelease(handle);
    }
    cuMemAddressFree(info->dptr, info->padded_size);
}
cuBLAS Workspaces
What They Are
For each combination of cuBLAS handle and CUDA stream, a workspace is allocated when a cuBLAS kernel requires it.

Workspace Configuration
bash
# Format: CUBLAS_WORKSPACE_CONFIG=:[SIZE]:[COUNT]
# Default: 2 * 4096 + 8 * 16 KiB

# Custom configuration
CUBLAS_WORKSPACE_CONFIG=:4096:2:16:8

# Disable workspaces entirely
CUBLAS_WORKSPACE_CONFIG=:0:0
Clearing Workspaces
python
# Clear all cuBLAS workspaces
torch._C._cuda_clearCublasWorkspaces()
cuFFT Plan Cache
Overview
LRU cache of cuFFT plans for repeated FFT operations on tensors of same geometry.

Cache Management APIs
API	Description
torch.backends.cuda.cufft_plan_cache.max_size	Cache capacity (default: 4096 for CUDA 10+)
torch.backends.cuda.cufft_plan_cache.size	Current number of plans
torch.backends.cuda.cufft_plan_cache.clear()	Clear the cache
Per-Device Cache
python
# Set cache capacity for device 1
torch.backends.cuda.cufft_plan_cache[1].max_size = 10

# Clear cache for device 0
torch.backends.cuda.cufft_plan_cache[0].clear()
Just-in-Time Compilation
PyTorch JIT-compiles some operations (e.g., torch.special.zeta) on CUDA tensors.

Kernel Cache Location
Platform	Default Cache Location
Linux/macOS	$XDG_CACHE_HOME/torch/kernels or $HOME/.cache/torch/kernels
Windows	Not yet supported
Environment Variables
bash
# Disable kernel cache
USE_PYTORCH_KERNEL_CACHE=0

# Custom cache path
PYTORCH_KERNEL_CACHE_PATH=/path/to/cache
Best Practices
Device-Agnostic Code
python
import argparse
import torch

parser = argparse.ArgumentParser(description='PyTorch Example')
parser.add_argument('--disable-cuda', action='store_true', help='Disable CUDA')
args = parser.parse_args()

if not args.disable_cuda and torch.cuda.is_available():
    args.device = torch.device('cuda')
else:
    args.device = torch.device('cpu')

# Use device for tensors
x = torch.empty((8, 42), device=args.device)
net = Network().to(device=args.device)
NVML-Based CUDA Check
To avoid fork-related CUDA initialization issues:

bash
PYTORCH_NVML_BASED_CUDA_CHECK=1
Using new_* Methods
Preserve device and dtype when creating new tensors:

python
cuda = torch.device('cuda')
x_cpu = torch.empty(2)
x_gpu = torch.empty(2, device=cuda)

# Preserves device
y_gpu = x_gpu.new_full([3, 2], fill_value=-5)

# Helper functions
y_cpu = torch.ones_like(x_cpu)
y_gpu = torch.zeros_like(x_gpu)
Pinned Memory Buffers
python
# Pin memory for faster host-to-GPU transfers
tensor = torch.empty(1000).pin_memory()

# Asynchronous copy
tensor_cuda = tensor.to(device='cuda', non_blocking=True)

# DataLoader with pinned memory
dataloader = DataLoader(dataset, pin_memory=True)
Use DistributedDataParallel Instead of DataParallel
python
# Recommended for multi-GPU training
from torch.nn.parallel import DistributedDataParallel as DDP

# Launch with torch.distributed.launch
model = DDP(model)
CUDA Graphs
What Are CUDA Graphs?
A CUDA graph records work (kernels and arguments) that a CUDA stream performs. After capture, the graph can be replayed multiple times with greatly reduced CPU overhead.

Benefits
Aspect	Benefit
CPU overhead	Single cudaGraphLaunch call instead of individual kernel launches
GPU execution	Slightly faster execution
Use case	CPU-limited networks with static shapes
Basic PyTorch API
python
g = torch.cuda.CUDAGraph()

# Placeholder input for capture
static_input = torch.empty((5,), device="cuda")

# Warmup before capture (on side stream)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        static_output = static_input * 2
torch.cuda.current_stream().wait_stream(s)

# Capture the graph
with torch.cuda.graph(g):
    static_output = static_input * 2

# Replay with new data
static_input.copy_(torch.full((5,), 3, device="cuda"))
g.replay()
print(static_output)  # [6, 6, 6, 6, 6]

static_input.copy_(torch.full((5,), 4, device="cuda"))
g.replay()
print(static_output)  # [8, 8, 8, 8, 8]
Capture Constraints (Will Cause Errors)
Constraint	Description
Capture on non-default stream	Use torch.cuda.graph which handles this automatically
CPU-GPU sync ops	.item() calls prohibited
Multiple concurrent captures	Only one capture at a time
Non-captured work during capture	No other CUDA work in process
Dynamic shapes	Shapes must be identical across replays
Violations Causing Silent Errors
Violation	Consequence
CPU work in capture	CPU work elided during replay
Changing memory addresses	Graph uses same virtual addresses each replay
Dynamic control flow	Undefined behavior (unless using torch.cond)
Whole-Network Capture Example
python
N, D_in, H, D_out = 640, 4096, 2048, 1024
model = torch.nn.Sequential(
    torch.nn.Linear(D_in, H),
    torch.nn.Dropout(p=0.2),
    torch.nn.Linear(H, D_out),
    torch.nn.Dropout(p=0.1)
).cuda()
loss_fn = torch.nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# Placeholders
static_input = torch.randn(N, D_in, device='cuda')
static_target = torch.randn(N, D_out, device='cuda')

# Warmup
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for i in range(3):
        optimizer.zero_grad(set_to_none=True)
        y_pred = model(static_input)
        loss = loss_fn(y_pred, static_target)
        loss.backward()
        optimizer.step()
torch.cuda.current_stream().wait_stream(s)

# Capture
g = torch.cuda.CUDAGraph()
optimizer.zero_grad(set_to_none=True)
with torch.cuda.graph(g):
    static_y_pred = model(static_input)
    static_loss = loss_fn(static_y_pred, static_target)
    static_loss.backward()
    optimizer.step()

# Replay for each batch
for data, target in zip(real_inputs, real_targets):
    static_input.copy_(data)
    static_target.copy_(target)
    g.replay()
Partial-Network Capture with make_graphed_callables
python
module1 = torch.nn.Linear(D_in, H).cuda()
module2 = torch.nn.Linear(H, D_out).cuda()
module3 = torch.nn.Linear(H, D_out).cuda()

# Graph only the safe parts
module1 = torch.cuda.make_graphed_callables(module1, (x,))
module2 = torch.cuda.make_graphed_callables(module2, (h,))
module3 = torch.cuda.make_graphed_callables(module3, (h,))

for data, target in zip(real_inputs, real_targets):
    optimizer.zero_grad(set_to_none=True)
    
    tmp = module1(data)  # Runs as graph
    
    if tmp.sum().item() > 0:
        tmp = module2(tmp)  # Runs as graph
    else:
        tmp = module3(tmp)  # Runs as graph
    
    loss = loss_fn(tmp, target)
    loss.backward()  # Backward runs as graph
    optimizer.step()
Usage with torch.cuda.amp
python
# Capture forward, loss, backward but NOT optimizer step
g = torch.cuda.CUDAGraph()
optimizer.zero_grad(set_to_none=True)
with torch.cuda.graph(g):
    with torch.cuda.amp.autocast():
        static_y_pred = model(static_input)
        static_loss = loss_fn(static_y_pred, static_target)
    scaler.scale(static_loss).backward()
    # Don't capture scaler.step(optimizer) or scaler.update()

for data, target in zip(real_inputs, real_targets):
    static_input.copy_(data)
    static_target.copy_(target)
    g.replay()
    scaler.step(optimizer)
    scaler.update()
Multiple Stream Capture
python
with torch.cuda.graph(g):
    # CORRECT: branches out and rejoins initial stream
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        cuda_work()
    torch.cuda.current_stream().wait_stream(s)
Sharing Memory Across Graphs
python
g1 = torch.cuda.CUDAGraph()
g2 = torch.cuda.CUDAGraph()

# Capture g1
with torch.cuda.graph(g1):
    static_out_1 = g1_workload(static_in_1)

# Capture g2 sharing g1's pool
with torch.cuda.graph(g2, pool=g1.pool()):
    static_out_2 = g2_workload(static_in_2)
Data-Dependent Control Flow with torch.cond
python
import torch

def true_fn(x):
    return x.sin()

def false_fn(x):
    return x.cos()

def foo(pred, x):
    with torch.inference_mode():
        return torch.cond(pred, true_fn, false_fn, [x])

# Compile with cudagraphs backend
compiled_foo = torch.compile(foo, backend="cudagraphs")

x = torch.randn(4, device="cuda")
pred = torch.tensor(False, device="cuda")

for i in range(3):
    y = compiled_foo(pred, x)  # Warmup, capture, then replay

y = compiled_foo(~pred, x)  # Uses false_fn branch
Summary: Module #7
Section	Key Topics
Custom Allocators	C++ allocator, CUDAPluggableAllocator, change_current_allocator
MemPool	Multiple allocators, NVLS, use_on_oom, reference counting
NVLink Tuning	Memory swizzling, H100/H200 optimization
cuBLAS Workspaces	Configuration, clearing workspaces
cuFFT Cache	Plan cache management, per-device settings
JIT Compilation	Kernel caching, environment variables
Best Practices	Device-agnostic code, pinned memory, DDP
CUDA Graphs	Capture, replay, constraints, memory sharing, torch.cond

📁 Module 8: Draft Export (Main), Reporting Issues, torch.optim
File: 08_draft_export_main_reporting_issues_optim.md

markdown
# Draft Export (Main), Reporting Issues & torch.optim

## Draft Export (Main Documentation)

> **Warning:** This feature is not meant to be used in production. It is designed as a tool for debugging `torch.export` tracing errors.

### What Is Draft Export?

`draft_export` is a version of export that:
- **Always** produces a graph, even with potential soundness issues
- Generates a report listing all issues encountered
- For custom operators without fake kernels, generates profiles to auto-create fake kernels

### Errors It Catches

| Error Type | Description |
|------------|-------------|
| Guard on data-dependent errors | Conditions that can't be evaluated during tracing |
| Constraint violation errors | Dynamic shape constraints not satisfied |
| Missing fake kernels | Custom operators without meta implementations |
| Incorrectly written fake kernels | Fake kernels that don't match eager behavior |

### How It Works

#### Normal Export (Problematic)
Example inputs → FakeTensors → Trace operations
↓
Hit data-dependent guard?
↓
ERROR ❌

text

#### Draft Export (Solution)
Example inputs → FakeTensors + Store real tensors
↓
Trace operations
↓
Hit problematic guard?
↓
Use real tensor value to evaluate
↓
Add runtime assert to graph
↓
Continue tracing ✅

text

### Key Mechanism: Real Tensor Tracing

As we trace with fake tensors, `draft_export` also runs operators on **stored real tensors** from example inputs:

| Problem | Solution |
|---------|----------|
| Can't evaluate `u0 >= 0` | Use real tensor value |
| Missing fake kernel | Run real kernel, return fake tensor with unbacked shapes |
| Incorrect fake kernel | Compare with real output, generate correct fake kernel |

### Basic Usage

#### Problematic Code

```python
class M(torch.nn.Module):
    def forward(self, x, y, z):
        res = torch.ops.mylib.foo2(x, y)  # Missing fake kernel!

        a = res.item()
        a = -a
        a = a // 3
        a = a + 5

        z = torch.cat([z, z])

        torch._check_is_size(a)
        torch._check(a < z.shape[0])

        return z[:a]

inp = (torch.tensor(3), torch.tensor(4), torch.ones(3, 3))

# This will FAIL
ep = torch.export.export(M(), inp)
Fixed with Draft Export
python
# This will SUCCEED (always produces a graph)
ep = torch.export.draft_export(M(), inp)
Debugging with tlparse
After running draft_export, you'll see:

text
#########################################################################################
WARNING: 2 issue(s) found during export, and it was not able to soundly produce a graph.
To view the report of failures in an html page, please run the command:
    `tlparse /tmp/export_angelayi/dedicated_log_torch_trace_axpofwe2.log --export`
Or, you can view the errors in python by inspecting `print(ep._report)`.
########################################################################################
View Errors in Python
python
print(ep._report)  # View all issues
Generate HTML Report
bash
tlparse /path/to/logfile.log --export
The HTML report includes:

Stacktrace of each error

List of local variables and their shapes

Information about how the guard was created

The Returned ExportedProgram
Guarantees:

Runnable for the example inputs

Returns correct results for at least the example inputs

Specialization Behavior:

Specializes on the code path taken during export

Adds runtime assertions for guards

Will fail if inputs violate assumed guards

Comparison with torch.jit.trace:

Feature	torch.jit.trace	draft_export
Branch specialization	Silent	Explicit with asserts
Safety	Unsound	More sound
Debugging	Poor	Rich reports
Generating Fake Kernels
Workflow
python
class M(torch.nn.Module):
    def forward(self, a, b):
        res = torch.ops.mylib.foo(a, b)  # no fake impl
        return res

# Step 1: Run draft_export
ep = draft_export(M(), (torch.ones(3, 4), torch.ones(3, 4)))

# Step 2: Generate fake kernels from profiles
with torch._library.fake_profile.unsafe_generate_fake_kernels(ep._report.op_profiles):
    decomp = ep.run_decompositions()

# Step 3: Test with new inputs
new_inp = (torch.ones(2, 3, 4), torch.ones(2, 3, 4))

# Step 4: Save profile for future use
save_op_profiles(ep._report.op_profiles, "op_profile.yaml")

# Step 5: Load profile later
loaded_op_profile = load_op_profiles("op_profile.yaml")
Operator Profile Example
python
"mylib.foo.default": {
    OpProfile(
        args_profile=(
            TensorMetadata(
                rank=2,
                dtype=torch.float32,
                device=torch.device("cpu"),
                layout=torch.strided,
            ),
            TensorMetadata(
                rank=2,
                dtype=torch.float32,
                device=torch.device("cpu"),
                layout=torch.strided,
            ),
        ),
        out_profile=TensorMetadata(
            rank=2,
            dtype=torch.float32,
            device=torch.device("cpu"),
            layout=torch.strided,
        ),
    )
}
Where to Go From Here
After creating an ExportedProgram with draft_export:

Use AOTInductor to optimize performance

Produce a runnable artifact for deployment

Use report to fix original torch.export errors

Reporting Issues with torch.compile
Ablation Testing
Identify which component is causing the issue:

python
# Test different backends
torch.compile(fn, backend="eager")           # TorchDynamo only
torch.compile(fn, backend="aot_eager")       # + AOTAutograd
torch.compile(fn, backend="aot_eager_decomp_partition")  # + decompositions
torch.compile(fn, backend="inductor")        # Full stack

# Test inductor modes
torch.compile(fn, backend="inductor", mode="default")
torch.compile(fn, backend="inductor", mode="reduce-overhead")
torch.compile(fn, backend="inductor", mode="max-autotune")

# Test dynamic shapes
torch.compile(fn, dynamic=True)   # Always use dynamic shapes
torch.compile(fn, dynamic=False)  # Never use dynamic shapes
torch.compile(fn, dynamic=None)   # Automatic
Creating a Reproducer
Ranked from most to least preferred:

Priority	Type	Description
1	Self-contained, small	<100 lines, no external deps
2	Self-contained, large	Large but self-contained
3	Manageable dependencies	e.g., pip install transformers
4	Complex setup	Requires Docker, datasets, etc.
Aspects to Check in Reproducer
Autograd: requires_grad=True inputs? backward() called?

Dynamic shapes: dynamic=True set? Varying shapes?

Custom operators: Any involved? Can you replicate with Python custom op API?

Configuration: torch._dynamo.config and torch._inductor.config settings

Context managers: torch.no_grad, AMP, activation checkpointing, etc.

Tensor subclasses: Any involved?

torch.optim
How to Use an Optimizer
Constructing an Optimizer
python
import torch.optim as optim

# Basic construction
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
optimizer = optim.Adam([var1, var2], lr=0.0001)

# With named parameters
optimizer = optim.SGD(model.named_parameters(), lr=0.01, momentum=0.9)
optimizer = optim.Adam([('layer0', var1), ('layer1', var2)], lr=0.0001)
Per-Parameter Options
python
# Different learning rates per layer
optim.SGD([
    {'params': model.base.parameters(), 'lr': 1e-2},
    {'params': model.classifier.parameters()}
], lr=1e-3, momentum=0.9)

# Different weight decay for biases
bias_params = [p for name, p in self.named_parameters() if 'bias' in name]
others = [p for name, p in self.named_parameters() if 'bias' not in name]

optim.SGD([
    {'params': others},
    {'params': bias_params, 'weight_decay': 0}
], weight_decay=1e-2, lr=1e-2)
Taking an Optimization Step
Standard step:

python
for input, target in dataset:
    optimizer.zero_grad()
    output = model(input)
    loss = loss_fn(output, target)
    loss.backward()
    optimizer.step()
With closure (for LBFGS, etc.):

python
for input, target in dataset:
    def closure():
        optimizer.zero_grad()
        output = model(input)
        loss = loss_fn(output, target)
        loss.backward()
        return loss
    optimizer.step(closure)
Optimizer Algorithms
Algorithm	Default	Has foreach?	Has fused?
Adadelta	foreach	yes	no
Adafactor	for-loop	no	no
Adagrad	foreach	yes	yes (cpu only)
Adam	foreach	yes	yes
AdamW	foreach	yes	yes
SparseAdam	for-loop	no	no
Adamax	foreach	yes	no
ASGD	foreach	yes	no
LBFGS	for-loop	no	no
Muon	for-loop	no	no
NAdam	foreach	yes	no
RAdam	foreach	yes	no
RMSprop	foreach	yes	no
Rprop	foreach	yes	no
SGD	foreach	yes	yes
Fused Implementation Stability
Algorithm	CPU	CUDA	MPS
Adagrad	beta	unsupported	unsupported
Adam	beta	stable	beta
AdamW	beta	stable	beta
SGD	beta	beta	beta
Learning Rate Schedulers
python
from torch.optim.lr_scheduler import ExponentialLR, MultiStepLR

optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
scheduler = ExponentialLR(optimizer, gamma=0.9)

for epoch in range(20):
    for input, target in dataset:
        optimizer.zero_grad()
        output = model(input)
        loss = loss_fn(output, target)
        loss.backward()
        optimizer.step()
    scheduler.step()  # Called AFTER optimizer.step()
Chaining Schedulers
python
scheduler1 = ExponentialLR(optimizer, gamma=0.9)
scheduler2 = MultiStepLR(optimizer, milestones=[30, 80], gamma=0.1)

for epoch in range(20):
    train(...)
    scheduler1.step()
    scheduler2.step()
Warning: Prior to PyTorch 1.1.0, schedulers were called before optimizer.step(). This changed in 1.1.0. Always call scheduler.step() after optimizer.step().

Available Schedulers
Scheduler	Description
LambdaLR	Custom lambda function
MultiplicativeLR	Multiply by custom function
StepLR	Decay by gamma every step_size epochs
MultiStepLR	Decay at specified milestones
ConstantLR	Multiply by factor for total_iters
LinearLR	Linear decay
ExponentialLR	Exponential decay
PolynomialLR	Polynomial decay
CosineAnnealingLR	Cosine annealing
ChainedScheduler	Chain multiple schedulers
SequentialLR	Sequential schedulers
ReduceLROnPlateau	Reduce when metric plateaus
CyclicLR	Cyclical learning rates
OneCycleLR	One-cycle policy
CosineAnnealingWarmRestarts	Cosine with restarts
Loading Optimizer State with Parameter Name Matching
When model architecture changes, you can load optimizer state by parameter names:

python
def names_matching(optimizer, state_dict):
    adapted_state_dict = deepcopy(optimizer.state_dict())
    
    for g_ind in range(len(state_dict['param_groups'])):
        # Copy hyperparameters
        for k, v in state_dict['param_groups'][g_ind].items():
            if k not in ['params', 'param_names']:
                adapted_state_dict['param_groups'][g_ind][k] = v
        
        # Match by name
        for param_id, param_name in zip(
                optimizer.state_dict()['param_groups'][g_ind]['params'],
                optimizer.state_dict()['param_groups'][g_ind]['param_names']):
            index_in_loaded = state_dict['param_groups'][g_ind]['param_names'].index(param_name)
            id_in_loaded = state_dict['param_groups'][g_ind]['params'][index_in_loaded]
            
            if id_in_loaded in state_dict['state']:
                adapted_state_dict['state'][param_id] = deepcopy(state_dict['state'][id_in_loaded])
    
    return adapted_state_dict

optimizer.register_load_state_dict_pre_hook(names_matching)
optimizer.load_state_dict(torch.load(PATH))
Python Data Structure Examples (ExportDB)
Dictionary
python
class Dictionary(torch.nn.Module):
    def forward(self, x, y):
        elements = {}
        elements["x2"] = x * x
        y = y * elements["x2"]
        return {"y": y}

# Result: Dictionary structures are inlined and flattened
Function with Kwargs
python
class FnWithKwargs(torch.nn.Module):
    def forward(self, pos0, tuple0, *myargs, mykw0, **mykwargs):
        out = pos0
        for arg in tuple0:
            out = out * arg
        # ... keyword args become positional in exported graph
List Contains
python
class ListContains(torch.nn.Module):
    def forward(self, x):
        assert x.size(-1) in [6, 2]
        assert x.size(0) not in [4, 5, 6]
        assert "monkey" not in ["cow", "pig"]
        return x + x
List Unpack
python
class ListUnpack(torch.nn.Module):
    def forward(self, args: list[torch.Tensor]):
        x, *y = args  # Unpacking erased after tracing
        return x + y[0]
User Guide Index
PyTorch User Guide structure:

Introduction
PyTorch Overview (60min blitz)

Get Started (installation)

Learn the Basics

Core Concepts
PyTorch Main Components

Torch Compile
Torch.compile

Torch.export

Developer Notes
Various development topics

Accelerator Integration
Device management, hooks, guard, autoload, operators, AMP, profiler

Summary: Module #8
Section	Key Topics
Draft Export	Debugging export errors, real tensor tracing, tlparse reports, fake kernel generation
Reporting Issues	Ablation testing, bisecting, creating reproducers
torch.optim	Optimizer construction, per-parameter options, step methods
Optimizer Algorithms	SGD, Adam, AdamW, foreach vs fused implementations
Learning Rate Schedulers	StepLR, CosineAnnealing, ReduceLROnPlateau, scheduler chaining
State Loading	Loading optimizer state with parameter name matching
ExportDB Examples	Dictionary, kwargs, list contains, list unpack
User Guide Index	Documentation structure overview

📁 Module 9: Weight Averaging (SWA & EMA), C++ Extensions, XPU, torch.compiler
File: 09_weight_averaging_cpp_extensions_xpu_compiler.md

markdown
# Weight Averaging (SWA & EMA), C++ Extensions, XPU & torch.compiler

## Weight Averaging (SWA and EMA)

`torch.optim.swa_utils` provides:
- `AveragedModel` - Implements Stochastic Weight Averaging (SWA) and Exponential Moving Average (EMA)
- `SWALR` - SWA learning rate scheduler
- `update_bn` - Updates batch normalization statistics for SWA/EMA models

### Background

| Technique | Description | Paper |
|-----------|-------------|-------|
| **SWA** | Stochastic Weight Averaging - averages weights for wider optima | [Averaging Weights Leads to Wider Optima and Better Generalization](https://arxiv.org/abs/1803.05407) |
| **EMA** | Exponential Moving Average - reduces training time with exponential weights | Variation of [Polyak averaging](https://paperswithcode.com/method/polyak-averaging) |

### Constructing Averaged Models

#### SWA Model

```python
from torch.optim.swa_utils import AveragedModel

# Create SWA averaged model
averaged_model = AveragedModel(model)
EMA Model
python
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

# Create EMA model with decay rate (default: 0.999)
decay = 0.999
averaged_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay))
EMA Equation:

text
W₀ᴱᴹᴬ = W₀ᵐᵒᵈᵉˡ
Wₜ₊₁ᴱᴹᴬ = decay × Wₜᴱᴹᴬ + (1 - decay) × Wₜ₊₁ᵐᵒᵈᵉˡ
Note: Decay should be close to 1.0 (e.g., 0.999). Smaller values can cause optimization convergence issues.

Updating Parameters
Call update_parameters() after optimizer.step():

python
# Update averages after optimizer step
averaged_model.update_parameters(model)
For SWA, this is usually skipped for some steps at the beginning of training.

Custom Averaging Strategies
Using avg_fn (per-parameter)
python
# Exponential moving average using avg_fn
ema_avg = lambda averaged_model_parameter, model_parameter, num_averaged: \
         0.9 * averaged_model_parameter + 0.1 * model_parameter

ema_model = AveragedModel(model, avg_fn=ema_avg)
Using multi_avg_fn (more efficient)
python
# More efficient using torch._foreach* functions
ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.9))
Parameter	Description
avg_fn	Function operating on each parameter tuple (avg_param, model_param)
multi_avg_fn	Function operating on tuple of parameter lists for batch operations
SWA Learning Rate Scheduler
SWALR anneals learning rate to a fixed value, then keeps it constant:

python
from torch.optim.swa_utils import SWALR

# Linear annealing to 0.05 over 5 epochs
swa_scheduler = SWALR(optimizer, 
                      anneal_strategy="linear", 
                      anneal_epochs=5, 
                      swa_lr=0.05)

# Cosine annealing
swa_scheduler = SWALR(optimizer, 
                      anneal_strategy="cos", 
                      anneal_epochs=5, 
                      swa_lr=0.05)
Updating Batch Normalization Statistics
python
from torch.optim.swa_utils import update_bn

# Update BN statistics for SWA/EMA model after training
update_bn(loader, swa_model)
Warning: update_bn assumes each batch is a tensor or list where the first element is the input to the network. For custom dataloader structures, manually update BN by doing forward passes.

Complete SWA Example
python
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn
from torch.optim.lr_scheduler import CosineAnnealingLR

# Setup
loader, optimizer, model, loss_fn = ...
swa_model = AveragedModel(model)
scheduler = CosineAnnealingLR(optimizer, T_max=300)
swa_start = 160
swa_scheduler = SWALR(optimizer, swa_lr=0.05)

# Training loop
for epoch in range(300):
    for input, target in loader:
        optimizer.zero_grad()
        loss_fn(model(input), target).backward()
        optimizer.step()
    
    if epoch > swa_start:
        swa_model.update_parameters(model)
        swa_scheduler.step()
    else:
        scheduler.step()

# Update BN statistics at the end
update_bn(loader, swa_model)

# Use SWA model for predictions
preds = swa_model(test_input)
Complete EMA Example
python
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

# Setup
loader, optimizer, model, loss_fn = ...
ema_model = AveragedModel(model, 
                          multi_avg_fn=get_ema_multi_avg_fn(0.999))

# Training loop - update EMA after every step
for epoch in range(300):
    for input, target in loader:
        optimizer.zero_grad()
        loss_fn(model(input), target).backward()
        optimizer.step()
        ema_model.update_parameters(model)  # Update after each step

# Update BN statistics at the end
update_bn(loader, ema_model)

# Use EMA model for predictions
preds = ema_model(test_input)
API Reference
python
# Classes
torch.optim.swa_utils.AveragedModel
torch.optim.swa_utils.SWALR

# Functions
torch.optim.swa_utils.get_ema_multi_avg_fn(decay=0.999)
torch.optim.swa_utils.update_bn(loader, model, device=None)
torch.utils.cpp_extension
Functions
Function	Description
CppExtension(name, sources, *args, **kwargs)	Creates C++ extension
CUDAExtension(name, sources, *args, **kwargs)	Creates CUDA extension
SyclExtension(name, sources, *args, **kwargs)	Creates SYCL extension
BuildExtension(*args, **kwargs)	Custom build extension
load(name, sources, **kwargs)	Loads extension at runtime
load_inline(name, cpp_sources, **kwargs)	Loads inline C++ code
include_paths()	Returns include paths
get_compiler_abi_compatibility_and_version()	Compiler ABI info
verify_ninja_availability()	Checks ninja availability
is_ninja_available()	Returns ninja availability
Usage Examples
python
from torch.utils.cpp_extension import load_inline, CUDAExtension, BuildExtension

# Load inline C++ code
cpp_source = """
torch::Tensor my_add(torch::Tensor a, torch::Tensor b) {
    return a + b;
}
"""
module = load_inline(name="my_extension",
                     cpp_sources=[cpp_source],
                     functions=["my_add"])

# Create CUDA extension
cuda_extension = CUDAExtension(
    name='my_cuda',
    sources=['src/my_kernel.cu', 'src/my_ops.cpp'],
    extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3']}
)
torch.xpu (Intel GPU Support)
Device Management
Function	Description
is_available()	Check if XPU is available
device_count()	Number of XPU devices
current_device()	Current device index
set_device(device)	Set current device
synchronize(device)	Synchronize device
device(device)	Context manager for device
Random Number Generator
Function	Description
get_rng_state()	Get current RNG state
set_rng_state(state)	Set RNG state
manual_seed(seed)	Set seed for current device
manual_seed_all(seed)	Set seed for all devices
seed()	Set random seed
initial_seed()	Get initial seed
Streams and Events
Class	Description
Stream	CUDA-like stream for XPU
Event	CUDA-like event for XPU
Graphs
Function/Class	Description
XPUGraph	XPU graph class
graph	Context manager for graph capture
make_graphed_callables()	Create graphed callables
is_current_stream_capturing()	Check if capturing
graph_pool_handle()	Get graph pool handle
Memory Management
Function/Class	Description
XPUPluggableAllocator	Pluggable allocator
change_current_allocator()	Change active allocator
empty_cache()	Release cached memory
memory_allocated()	Memory occupied by tensors
memory_reserved()	Memory managed by allocator
max_memory_allocated()	Peak tensor memory
max_memory_reserved()	Peak reserved memory
mem_get_info()	Free and total memory
memory_snapshot()	Snapshot of allocator state
memory_stats()	Detailed memory stats
set_per_process_memory_fraction()	Limit memory per process
get_per_process_memory_fraction()	Get memory limit
MemPool	Memory pool for custom allocators
use_mem_pool	Context manager for MemPool
Device Capabilities
Function	Description
get_device_name(device)	Device name
get_device_capability(device)	Device capability
get_arch_list()	Supported architectures
get_gencode_flags()	Compiler flags
is_bf16_supported()	BF16 support
is_tf32_supported()	TF32 support
torch.compiler (Overview)
What Is torch.compiler?
torch.compiler is a namespace surfacing internal compiler methods. The main function is torch.compile.

Underlying Technologies
Component	Description
TorchDynamo (torch._dynamo)	Uses CPython Frame Evaluation API to safely capture PyTorch graphs
TorchInductor	Default deep learning compiler generating fast code (uses OpenAI Triton for GPUs)
AOT Autograd	Captures forward AND backward passes ahead-of-time
Supported Backends
Training & Inference
Backend	Description
backend="inductor"	TorchInductor (default)
backend="cudagraphs"	CUDA graphs with AOT Autograd
backend="ipex"	Intel Extension for PyTorch on CPU
Inference-Only
Backend	Description
backend="tensorrt"	Torch-TensorRT (requires import torch_tensorrt)
backend="ipex"	IPEX inference on CPU
backend="tvm"	Apache TVM
backend="openvino"	OpenVINO
Important Notes
python
# List available backends
torch.compiler.list_backends()

# Note: torch.compile may not support recent Python versions
# Error: "torch.compile is not supported on Python 3.xx.0+"
Note: Terms torch.compile, TorchDynamo, and torch.compiler may be used interchangeably in documentation.

Non-strict Tracing Programming Model (Summary)
Key Points
Non-strict tracing is less strict than Dynamo but may result in silent incorrectness

Runs Python function and records Tensor operations into a trace

Function must be pure (no side effects, deterministic, explicit inputs/outputs)

No direct Tensor.data_ptr() manipulation

May specialize on variables and treat them as constants

make_fx Example
python
from torch.fx.experimental.proxy_tensor import make_fx

def f(x):
    if x.shape[0] > 2:
        return x ** 2 / 6
    else:
        return x * 3

x = torch.randn(3)
gm = make_fx(f, tracing_mode="fake")(x)
gm.print_readable()
Pure Functions Required
Property	Description
Determinism	Same inputs → same output
No side effects	No external state modification
Explicit I/O	All inputs via parameters, outputs returned
Specialization
All non-Tensor variables are treated as constants:

python
def f(x, y):
    return x + y

x = torch.tensor([0, 1, 2])
y = 3.14
gm = make_fx(f, tracing_mode="fake")(x, y)
# 3.14 is a constant in the graph
Draft Export (Summary)
Purpose
Debugging tool for torch.export tracing errors - not for production.

Errors Caught
Guard on data-dependent errors

Constraint violation errors

Missing fake kernels

Incorrectly written fake kernels

How It Works
Uses real tensor tracing - runs operators on stored real tensors alongside fake tensors.

Basic Usage
python
# Replace torch.export.export with draft_export
ep = torch.export.draft_export(M(), inp)
Debugging
bash
# Generate HTML report
tlparse /path/to/log.log --export
python
# View errors in Python
print(ep._report)
Fake Kernel Generation
python
with torch._library.fake_profile.unsafe_generate_fake_kernels(ep._report.op_profiles):
    decomp = ep.run_decompositions()
Summary: Module #9
Section	Key Topics
SWA & EMA	AveragedModel, SWALR, update_bn, weight averaging strategies
C++ Extensions	CppExtension, CUDAExtension, load_inline, BuildExtension
XPU (Intel GPU)	Device management, RNG, streams, graphs, memory management
torch.compiler	TorchDynamo, TorchInductor, AOT Autograd, backends
Non-strict Tracing	make_fx, pure functions, specialization
Draft Export	Real tensor tracing, fake kernel generation, tlparse

📁 Module 10: Joint with Descriptors, Zero-One Specialization, torch.export, Profiling, Fake Tensors
File: 10_joint_descriptors_export_profiling_fake_tensors.md

markdown
# Joint with Descriptors, Zero-One Specialization, torch.export, Profiling & Fake Tensors

## Joint with Descriptors

### Overview

**Joint with descriptors** is an experimental API for exporting a traced joint graph that supports all of `torch.compile`'s features in full generality. After processing, it can be converted back into a differentiable callable that executes normally.

### Use Case: Autoparallel

Used to implement autoparallel - a system that takes a model and reshards inputs and parameters to create a distributed SPMD (Single Program Multiple Data) program.

### Key Functions

```python
from torch._functorch.aot_autograd import (
    aot_export_joint_with_descriptors,
    aot_compile_joint_with_descriptors
)
Function	Description
aot_export_joint_with_descriptors	Export joint graph with descriptors
aot_compile_joint_with_descriptors	Compile joint graph with descriptors
Descriptor Types
Input Descriptors
Descriptor	Purpose
AOTInput	Base input class
ParamAOTInput	Model parameters
BufferAOTInput	Model buffers
PlainAOTInput	Regular tensor inputs
SubclassGetAttrAOTInput	Subclass attribute access
SubclassSizeAOTInput	Subclass size query
SubclassStrideAOTInput	Subclass stride query
SyntheticBaseAOTInput	Synthetic/special inputs
ViewBaseAOTInput	View operations
BackwardTokenAOTInput	Backward pass tokens
PhiloxForwardSeedAOTInput	RNG seed (forward)
PhiloxForwardBaseOffsetAOTInput	RNG offset (forward)
PhiloxBackwardSeedAOTInput	RNG seed (backward)
PhiloxBackwardBaseOffsetAOTInput	RNG offset (backward)
DummyAOTInput	Placeholder input
Output Descriptors
Descriptor	Purpose
AOTOutput	Base output class
PlainAOTOutput	Regular tensor output
GradAOTOutput	Gradient output
InputMutationAOTOutput	Mutated input output
SavedForBackwardsAOTOutput	Saved tensors for backward
IntermediateBaseAOTOutput	Intermediate values
DummyAOTOutput	Placeholder output
PhiloxUpdatedForwardOffsetAOTOutput	Updated RNG offset (forward)
PhiloxUpdatedBackwardOffsetAOTOutput	Updated RNG offset (backward)
SubclassGetAttrAOTOutput	Subclass attribute output
SubclassSizeAOTOutput	Subclass size output
SubclassStrideAOTOutput	Subclass stride output
FX Utilities
python
from torch._functorch._aot_autograd.fx_utils import (
    # Various utilities for working with FX graphs
)
The Zero-One Specialization Problem
What It Is
In torch.compile, we specialize automatically on inputs with sizes 0 or 1 and assume remaining inputs cannot be 0 or 1.

Why It Happens
This simplifies:

Contiguity checks

Broadcasting checks

Avoiding extra guards

The Problem
This causes issues for sparse models with tensors of size 0, 1, or 2.

Example: Hand tracking where dimension size N = 0, 1, or 2 may lead to different graph behaviors. Simply hoping the N > 2 model generalizes can expose soundness issues.

Key Insight
While it's possible to stop specializing on 0/1 upfront, normal PyTorch code often reintroduces 0/1 guards because many conditions check for values being 0 or 1.

See Also
Dynamic shapes documentation

torch.export documentation

What is a specialization

Backed vs Unbacked SymInts

torch.export API Reference
Core Functions
Function	Description
torch.export.export	Main export function
torch.export.save	Save exported program
torch.export.load	Load exported program
torch.export.draft_export	Debug version that always produces a graph
torch.export.register_dataclass	Register dataclass as PyTree for export
Core Class: ExportedProgram
The main output container with methods for graph inspection, module unflattening, decomposition, and serialization.

Dynamic Shapes Module
Class/Function	Description
Dim	Define dynamic dimensions
ShapesCollection	Collection of dynamic shape specifications
AdditionalInputs	Extra inputs for dynamic shapes
refine_dynamic_shapes_from_suggested_fixes	Auto-fix shape constraints
Submodules
Module	Purpose
torch.export.unflatten	Restore module hierarchy from flattened graph
torch.export.decomp_utils	Operator decomposition utilities
torch.export.experimental	Experimental features
torch.export.passes	Graph optimization passes
torch.export.pt2_archive	Packaging for deployment
torch.export.custom_ops	Custom operator support
torch.export.custom_obj	Custom object serialization
torch.export.graph_signature	Input/output signature metadata
torch.export Programming Model
Basics of Tracing
torch.export.export captures a graph by:

Tracing execution on "example" inputs

Recording PyTorch operations along the traced path

Capturing conditions that guard correctness

Strict vs Non-Strict Tracing
Mode	Method	Pros	Cons
Non-Strict	Normal Python interpreter with fake Tensors	Supports all Python features	Fewer guarantees
Strict	TorchDynamo bytecode analysis	Additional Python-level safety	Some Python features unsupported
Recommendation: Use non-strict mode (soon to be default)

Static vs Dynamic Values
Static Values
Fixed at export time

Hard-coded into graph

Cannot change between runs

python
class MyMod(torch.nn.Module):
    def forward(self, x, y):
        z = y + 7
        return x + z

m = torch.export.export(MyMod(), (torch.randn(1), 3))
# Result: add = torch.ops.aten.add.Tensor(arg0_1, 10)  # 3+7=10 burned in
Dynamic Values
Can change from run to run

Behave like normal function arguments

Which Values Are Static vs Dynamic?
Type	Status
Tensor data	Dynamic
Tensor shapes	Static by default (can override with dynamic_shapes)
Tensor device/dtype	Static
Python primitives (int, float, bool, str, None)	Static
Container structure (list length, dict keys)	Static
Container elements	Recursive rules
Input Types
Supported by default:

Tensor

Python primitives (int, float, bool, str, None)

Python containers (list, tuple, dict, namedtuple)

Custom Input Types (PyTree)
python
from dataclasses import dataclass

@dataclass
class Input:
    f: torch.Tensor
    p: torch.Tensor

import torch.utils._pytree as pytree
pytree.register_dataclass(Input)

class M(torch.nn.Module):
    def forward(self, x: Input):
        return x.f + 1

torch.export.export(M(), (Input(f=torch.ones(10, 4), p=torch.zeros(10, 4)),))
Optional Inputs
Optional inputs are specialized to their default values:

python
class M(torch.nn.Module):
    def forward(self, x, y=None):
        if y is not None:
            return y * x
        return x + x

# With y passed → graph includes multiplication
# Without y → graph includes addition only
Control Flow
Static Control Flow
Python control flow over static values works transparently:

if statements: only the traced branch is captured

Loops: unrolled in the graph

Dynamic Control Flow
Shape-Dependent:

Condition depends on dynamic shape

Concrete value known during tracing

Emit guard and continue

Data-Dependent:

Must use explicit PyTorch operators

Cannot use Python if/else

python
# ❌ Wrong - data-dependent if
class M_old(torch.nn.Module):
    def forward(self, x):
        if x.sum() > 0:
            return x.sin()
        else:
            return x.cos()

# ✅ Correct - using torch.cond
class M_new(torch.nn.Module):
    def forward(self, x):
        return torch.cond(
            pred=x.sum() > 0,
            true_fn=lambda x: x.sin(),
            false_fn=lambda x: x.cos(),
            operands=(x,),
        )
Special Case: Data-Dependent Dynamic Shapes
python
# ❌ Won't work - nz.shape[0] depends on data
class M_old(torch.nn.Module):
    def forward(self, x):
        nz = x.nonzero()
        if nz.shape[0] > 0:
            return x.sin()
        else:
            return x.cos()

# ✅ Add assertion to guide tracing
class M_new(torch.nn.Module):
    def forward(self, x):
        nz = x.nonzero()
        torch._check(nz.shape[0] > 0)  # Assertion for compiler
        if nz.shape[0] > 0:
            return x.sin()
        else:
            return x.cos()
Symbolic Shapes
Concept	Description
Symbol	Variable representing a dynamic Tensor shape
Backed dynamic	Concrete value known from example inputs
Unbacked dynamic	Depends on input data, unknown concrete value
Fake Implementations
python
def meta_index_select(self, dim, index):
    result_size = list(self.size())
    if self.dim() > 0:
        result_size[dim] = index.numel()
    return self.new_empty(result_size)
Custom Operators
python
@torch.library.custom_op("mylib::sin", mutates_args=())
def sin(x: Tensor) -> Tensor:
    x_np = x.numpy()
    y_np = np.sin(x_np)
    return torch.from_numpy(y_np)

@torch.library.register_fake("mylib::sin")
def _(x: Tensor) -> Tensor:
    return torch.empty_like(x)
Module State Rules
State Type	Can Read?	Can Update?	Notes
Static regular attribute (primitive)	✅	✅	Values burned into graph
Dynamic regular attribute (Tensor)	✅	❌	Must be buffer instead
Buffer	✅	✅	In-place or assignment
Parameter	✅	❌	Use torch.no_grad
Profiling torch.compile Performance
What to Use torch.profiler For
Kernel-level granularity performance analysis

Identifying graph breaks

Resource utilization at program level

Basic Profiling Example
python
import torch
from torchvision.models import resnet18

device = 'cuda'
model = resnet18().to(device)
inputs = [torch.randn((5, 3, 224, 224), device=device) for _ in range(10)]

model_c = torch.compile(model)

def fwd_bwd(inp):
    out = model_c(inp)
    out.sum().backward()

# Warm up
fwd_bwd(inputs[0])

with torch.profiler.profile() as prof:
    for i in range(1, 4):
        fwd_bwd(inputs[i])
        prof.step()

prof.export_chrome_trace("trace.json")
Viewing Chrome Traces
Open Chrome browser

Navigate to chrome://tracing

Load the JSON file

Keyboard Shortcuts:

w / s - Zoom in/out

a / d - Scroll left/right

? - Help screen

Working Around CUDA Graph Profiling Issues
python
import torch

# Add this at the top of your program
torch.profiler._utils._init_for_cuda_graphs()

# ... rest of program
Understanding Compilation Time
python
# Non-graphical format
torch._dynamo.utils.compile_times()

# Profile compilation
with torch.profiler.profile() as prof:
    with torch.profiler.record_function("warmup compile"):
        warmup_compile()
    with torch.profiler.record_function("model compile"):
        fwd_bwd(inputs[0])
Finding Graph Breaks
Look for these profiler events:

Event	Description
Torch-Compiled Region	Covers entire compiled region (PyTorch 2.2+)
CompiledFunction	Appears when gradients required (PyTorch 2.0+)
Graph breaks appear as:

Nested "Torch-Compiled Region" events

Multiple "CompiledFunction" events split by breaks

Operator Kernels
When an operator is launched, expect:

CPU-side event - Kernel launch on CPU

Kernel launch - GPU kernel launch (cuLaunchKernel)

GPU-side event - Kernel execution on GPU

Inductor-generated Triton kernels:

CPU event prefixed with "triton_"

Kernel launch as cuLaunchKernel

GPU event with name based on inductor config

Launch Overhead
Sign of CPU-bound model: Large gaps between GPU kernels

text
[GPU Kernel] ....... [GPU Kernel] ....... [GPU Kernel]
              ↑ Gap               ↑ Gap
Solution: Enable CUDA graphs when using inductor

Fake Tensors
Motivation
Fake tensors allow running tensor operations to understand output sizes/dtypes/devices WITHOUT actually running the operations or using GPU memory.

What Are Fake Tensors?
A fake tensor is like a real tensor in all respects except it doesn't have any data. It provides:

Accurate shape/dtype/device metadata

No memory allocation for data

Fast compilation-time analysis

Related Work
Concept	Description
Meta tensor	Tensor with device='meta' - doesn't model devices well
Tensor subclass	Subclass torch.Tensor to customize behavior
Dynamic shapes	Symbolic sizes propagated through operations
Overall Architecture
All fake tensors are associated with a FakeTensorMode:

python
from torch._subclasses.fake_tensor import FakeTensorMode

# Create a fake mode
fake_mode = FakeTensorMode()
converter = fake_mode.fake_tensor_converter

# Fakeify some real tensors
fake_x = converter.from_real_tensor(fake_mode, x)

with fake_mode:
    # Do operations on fake tensors
    fake_y = fake_x * 2
    fake_z = torch.empty(20)  # Auto-fakeified
Key API Functions
python
from torch._subclasses.fake_tensor import FakeTensorMode, unset_fake_temporarily

# Detect existing fake mode
from torch._guards import detect_fake_mode
fake_mode = detect_fake_mode(args)

# Temporarily disable fake mode
with unset_fake_temporarily():
    # Real tensor compute here
    pass
FakeTensorProp for FX Graphs
python
from torch.fx.passes.fake_tensor_prop import FakeTensorProp

# Propagate fake tensors through FX graph
FakeTensorProp(gm).propagate(*real_inputs)

# With existing fake mode
FakeTensorProp(gm, mode=fake_mode).propagate(*real_inputs)

# If inputs are already fake
FakeTensorProp(gm, mode=fake_mode).propagate_dont_convert_inputs(*fake_inputs)
Implementation Details
Representation: Fake tensor is a __torch_dispatch__ tensor subclass of a meta tensor.

Key property: Lies about device (appears as CPU/CUDA but actually meta)

Meta kernel: Real kernel that only allocates outputs, no data compute

How Operators Are Implemented
Run meta kernel on input fake tensors

For factory functions: call with device='meta'

Convert result to fake tensor with correct output device

Performance Characteristics
Fake tensors are fast (no data compute) but can be slow in Python due to:

Decomposition overhead

Symbolic shape complexity

Fastpaths:

Pointwise ops have hand-coded propagation rules

Avoid PrimTorch decompositions where possible

Interaction with Dynamic Shapes
Every FakeTensorMode contains a ShapeEnv

They live and die together

Fake tensor handles unbacked SymInt memoization

Resources
Colab Tutorial: Using FakeTensor To Determine Max Batch Size

Summary: Module #10
Section	Key Topics
Joint with Descriptors	aot_export_joint_with_descriptors, descriptor types, autoparallel
Zero-One Specialization	Automatic specialization on 0/1, sparse model issues
torch.export API	export, save, load, ExportedProgram, dynamic shapes
Export Programming Model	Static/dynamic values, control flow, symbolic shapes, custom operators
Profiling	torch.profiler, chrome traces, graph breaks, kernel analysis
Fake Tensors	FakeTensorMode, meta kernels, shape propagation, dynamic shapes
```
---
# Tensorflow AREA:
```python
# ============================================================================
# TENSORFLOW 2.x COMPLETE LEARNING GUIDE
# ============================================================================
# This guide is structured as a progressive learning path with 6 modules
# Each module builds upon previous knowledge
# Estimated reading time: 2-3 hours
# ============================================================================

# ============================================================================
# MODULE 1: TENSORFLOW BASICS & FIRST NEURAL NETWORK
# ============================================================================
# Learning Objectives:
# - Understand TensorFlow basics and tensors
# - Build first neural network with Keras Sequential API
# - Train and evaluate a model on MNIST dataset
# ============================================================================

"""
1.1 WHAT IS TENSORFLOW?
-----------------------
TensorFlow is an end-to-end machine learning platform. Key concepts:
- Tensors: Multi-dimensional arrays (like NumPy arrays but GPU-compatible)
- tf.keras: High-level API for building neural networks
- Eager execution: Operations run immediately (no sessions needed)

1.2 YOUR FIRST NEURAL NETWORK - MNIST DIGIT RECOGNITION
--------------------------------------------------------
The "Hello World" of deep learning: Recognizing handwritten digits
"""

import tensorflow as tf
import numpy as np

# Load the MNIST dataset (60k training, 10k test images)
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values from 0-255 to 0-1 (improves training)
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build the model architecture
model = tf.keras.Sequential([
    # Flatten: Convert 28x28 image to 1D array (784 pixels)
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    
    # Dense: Fully connected layer with 128 neurons, ReLU activation
    tf.keras.layers.Dense(128, activation='relu'),
    
    # Dropout: Randomly turns off 20% of neurons (prevents overfitting)
    tf.keras.layers.Dropout(0.2),
    
    # Output layer: 10 neurons (one per digit 0-9)
    tf.keras.layers.Dense(10)
])

# Compile the model with optimizer, loss function, and metrics
model.compile(
    optimizer='adam',           # Adaptive learning rate optimizer
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Train the model for 5 epochs
model.fit(x_train, y_train, epochs=5)

# Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")

"""
KEY CONCEPTS EXPLAINED:
- Epoch: One complete pass through the entire training dataset
- Batch: Subset of data processed before model weights are updated
- Loss function: Measures how wrong predictions are
- Optimizer: Algorithm that adjusts weights to minimize loss
- Activation function: Adds non-linearity (ReLU, Sigmoid, Tanh)
- Overfitting: Model memorizes training data but fails on new data
"""

# ============================================================================
# MODULE 2: IMAGE CLASSIFICATION WITH FASHION MNIST
# ============================================================================
# Learning Objectives:
# - Work with real-world image data
# - Understand data preprocessing and normalization
# - Build more complex models
# - Visualize predictions
# ============================================================================

"""
2.1 UNDERSTANDING YOUR DATA
---------------------------
Fashion MNIST: 70,000 grayscale images of clothing (10 categories)
- Training: 60,000 images
- Testing: 10,000 images
- Image size: 28x28 pixels
- Categories: T-shirt, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Boot
"""

# Load Fashion MNIST
fashion_mnist = tf.keras.datasets.fashion_mnist
(train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()

# Class names for labeling
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

# Explore data shapes
print(f"Training images shape: {train_images.shape}")  # (60000, 28, 28)
print(f"Training labels: {len(train_labels)}")         # 60000
print(f"Pixel values range: {train_images.min()} to {train_images.max()}")  # 0 to 255

# Preprocess: Scale pixel values to 0-1 range
train_images = train_images / 255.0
test_images = test_images / 255.0

"""
2.2 BUILDING A BETTER MODEL
---------------------------
Key improvements over Module 1:
- More neurons in hidden layer
- No Dropout in this version (simpler for learning)
- Different activation strategy
"""

# Build the model
model = tf.keras.Sequential([
    # Flatten the 2D image to 1D
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    
    # Hidden layer with 128 neurons and ReLU activation
    tf.keras.layers.Dense(128, activation='relu'),
    
    # Output layer (10 classes) - returns logits
    tf.keras.layers.Dense(10)
])

# Compile with Adam optimizer and sparse categorical crossentropy
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Train for 10 epochs
history = model.fit(
    train_images, 
    train_labels, 
    epochs=10,
    validation_split=0.2  # Use 20% of training data for validation
)

# Evaluate on test data
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")

"""
2.3 MAKING PREDICTIONS
----------------------
Understanding model confidence and interpreting outputs
"""

# Add softmax layer to convert logits to probabilities
probability_model = tf.keras.Sequential([model, tf.keras.layers.Softmax()])

# Make predictions on test set
predictions = probability_model.predict(test_images)

# First prediction results
print(f"Prediction confidence for class 0: {predictions[0][0]:.6f}")
print(f"Predicted class: {np.argmax(predictions[0])}")  # 9 = Ankle boot
print(f"Actual label: {test_labels[0]}")

"""
UNDERSTANDING MODEL OUTPUTS:
- Logits: Raw outputs from last layer (can be any number)
- Probabilities: Logits passed through softmax (sum to 1.0)
- Confidence: Probability value for predicted class
- Correct prediction: argmax(probabilities) == true label
"""

# ============================================================================
# MODULE 3: REGRESSION - PREDICTING NUMERIC VALUES
# ============================================================================
# Learning Objectives:
# - Understand difference between classification and regression
# - Handle numeric features with different scales
# - Build models for continuous value prediction
# - Use normalization for better training
# ============================================================================

"""
3.1 REGRESSION VS CLASSIFICATION
-------------------------------
Classification: Predict categories (e.g., dog vs cat)
Regression: Predict continuous values (e.g., price, temperature, fuel efficiency)

3.2 AUTO MPG DATASET - PREDICTING FUEL EFFICIENCY
-------------------------------------------------
Features: Cylinders, Displacement, Horsepower, Weight, Acceleration, Model Year
Target: Miles Per Gallon (MPG) - continuous value
"""

# Load and prepare the Auto MPG dataset
import pandas as pd

url = 'http://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data'
column_names = ['MPG', 'Cylinders', 'Displacement', 'Horsepower', 'Weight',
                'Acceleration', 'Model Year', 'Origin']

dataset = pd.read_csv(url, names=column_names, na_values='?', 
                      comment='\t', sep=' ', skipinitialspace=True)

# Handle missing values
dataset = dataset.dropna()

# One-hot encode the 'Origin' column
dataset['Origin'] = dataset['Origin'].map({1: 'USA', 2: 'Europe', 3: 'Japan'})
dataset = pd.get_dummies(dataset, columns=['Origin'], prefix='', prefix_sep='')

# Split into training (80%) and test (20%)
train_dataset = dataset.sample(frac=0.8, random_state=0)
test_dataset = dataset.drop(train_dataset.index)

# Separate features and labels
train_features = train_dataset.copy()
test_features = test_dataset.copy()
train_labels = train_features.pop('MPG')
test_labels = test_features.pop('MPG')

"""
3.3 FEATURE NORMALIZATION
-------------------------
Why normalize? Features have different scales:
- Cylinders: 3-8
- Horsepower: 46-230
- Weight: 1649-4997

Without normalization, features with larger values dominate training
"""

# Create normalization layer
normalizer = tf.keras.layers.Normalization(axis=-1)
normalizer.adapt(np.array(train_features))

# Linear regression with multiple inputs
linear_model = tf.keras.Sequential([
    normalizer,           # Normalize all features
    tf.keras.layers.Dense(1)  # Single output for regression
])

linear_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.1),
    loss='mean_absolute_error'  # Better for regression than crossentropy
)

# Train the model
history = linear_model.fit(
    train_features, train_labels,
    epochs=100,
    validation_split=0.2,
    verbose=0  # Suppress output for brevity
)

# Evaluate
test_results = linear_model.evaluate(test_features, test_labels, verbose=0)
print(f"Mean Absolute Error: {test_results:.2f} MPG")

"""
3.4 DEEP NEURAL NETWORK FOR REGRESSION
--------------------------------------
Adding hidden layers for better performance
"""

def build_and_compile_dnn_model(norm_layer):
    model = tf.keras.Sequential([
        norm_layer,
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1)  # Single output for regression
    ])
    model.compile(
        loss='mean_absolute_error',
        optimizer=tf.keras.optimizers.Adam(0.001)
    )
    return model

# Build and train DNN model
dnn_model = build_and_compile_dnn_model(normalizer)
history = dnn_model.fit(
    train_features, train_labels,
    validation_split=0.2,
    verbose=0,
    epochs=100
)

dnn_test_results = dnn_model.evaluate(test_features, test_labels, verbose=0)
print(f"DNN Mean Absolute Error: {dnn_test_results:.2f} MPG")

# ============================================================================
# MODULE 4: TEXT CLASSIFICATION - SENTIMENT ANALYSIS
# ============================================================================
# Learning Objectives:
# - Process and prepare text data
# - Understand text vectorization
# - Build models for sentiment analysis
# - Handle binary classification problems
# ============================================================================

"""
4.1 TEXT PREPROCESSING
---------------------
Text data needs special handling:
- Standardization: Convert to lowercase, remove punctuation
- Tokenization: Split text into individual words/tokens
- Vectorization: Convert tokens to numbers (indices)
- Sequence padding: Make all sequences same length
"""

# Load IMDB dataset (50,000 movie reviews)
imdb = tf.keras.datasets.imdb

# Load with vocabulary size limit of 10,000 most common words
(train_texts, train_labels), (test_texts, test_labels) = imdb.load_data(num_words=10000)

# Pad sequences to same length
from tensorflow.keras.preprocessing import sequence
max_length = 500
train_padded = sequence.pad_sequences(train_texts, maxlen=max_length)
test_padded = sequence.pad_sequences(test_texts, maxlen=max_length)

"""
4.2 BUILDING TEXT CLASSIFICATION MODEL
-------------------------------------
Key components:
- Embedding layer: Converts word indices to dense vectors
- GlobalAveragePooling1D: Reduces sequence dimension
- Dense layers for classification
"""

# Build model
text_model = tf.keras.Sequential([
    # Embedding: Maps words to vectors (learns word relationships)
    tf.keras.layers.Embedding(10000, 16, input_length=max_length),
    
    # Global pooling: Averages all word vectors in the sequence
    tf.keras.layers.GlobalAveragePooling1D(),
    
    # Hidden layer
    tf.keras.layers.Dense(16, activation='relu'),
    
    # Output layer with sigmoid (binary classification)
    tf.keras.layers.Dense(1, activation='sigmoid')
])

text_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',  # For binary classification
    metrics=['accuracy']
)

# Train the model
history = text_model.fit(
    train_padded, train_labels,
    epochs=10,
    validation_split=0.2,
    batch_size=512,
    verbose=0
)

# Evaluate
loss, accuracy = text_model.evaluate(test_padded, test_labels, verbose=0)
print(f"Text classification accuracy: {accuracy:.4f}")

"""
4.3 UNDERSTANDING EMBEDDINGS
---------------------------
Embeddings are vector representations of words where:
- Similar words have similar vectors
- Relationships can be captured (king - man + woman = queen)
- Dimension typically 50-300 (larger = more expressive)
"""

# ============================================================================
# MODULE 5: PREVENTING OVERFITTING
# ============================================================================
# Learning Objectives:
# - Identify overfitting in models
# - Use regularization techniques
# - Implement dropout and weight regularization
# - Use early stopping
# ============================================================================

"""
5.1 WHAT IS OVERFITTING?
-----------------------
Overfitting occurs when a model:
- Performs well on training data
- Performs poorly on unseen test data
- "Memorizes" noise instead of learning patterns

Signs of overfitting:
- Training loss keeps decreasing
- Validation loss starts increasing
- Large gap between training and validation accuracy
"""

"""
5.2 REGULARIZATION TECHNIQUES
---------------------------
1. L1/L2 Regularization: Penalizes large weights
   - L1: Encourages sparse weights (some become zero)
   - L2: Encourages small weights (weight decay)

2. Dropout: Randomly drops neurons during training
   - Forces network to learn redundant representations
   - Typical rates: 0.2 to 0.5

3. Early Stopping: Stop training when validation loss stops improving
"""

# Example: Model with multiple regularization techniques
def create_regularized_model():
    model = tf.keras.Sequential([
        # L2 regularization on first dense layer
        tf.keras.layers.Dense(512, activation='relu', 
                              kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        
        # Dropout layer (50% dropout rate)
        tf.keras.layers.Dropout(0.5),
        
        tf.keras.layers.Dense(512, activation='relu',
                              kernel_regularizer=tf.keras.regularizers.l2(0.001)),
        tf.keras.layers.Dropout(0.5),
        
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# Early stopping callback
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',     # Monitor validation loss
    patience=5,             # Stop after 5 epochs without improvement
    restore_best_weights=True  # Restore best model
)

"""
5.3 DATA AUGMENTATION
--------------------
For image data, create variations of training images:
- Rotation: Rotate image slightly
- Zoom: Zoom in/out
- Flip: Horizontal flip
- Shift: Translate image
- Brightness: Adjust brightness

This effectively increases dataset size and improves generalization
"""

# Example data augmentation for images
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomFlip("horizontal"),
])

# ============================================================================
# MODULE 6: LOADING AND PREPROCESSING CUSTOM DATA
# ============================================================================
# Learning Objectives:
# - Load images from directories
# - Create efficient data pipelines with tf.data
# - Apply data augmentation
# - Handle large datasets efficiently
# ============================================================================

"""
6.1 LOADING IMAGES FROM DISK
---------------------------
Most real-world projects load data from disk, not built-in datasets
"""

# Using image_dataset_from_directory (easiest method)
from tensorflow.keras.preprocessing import image_dataset_from_directory

# Assuming directory structure:
# data/
#   train/
#     class_a/
#     class_b/
#   validation/
#     class_a/
#     class_b/

# Load training data
train_ds = image_dataset_from_directory(
    'data/train',
    validation_split=0.2,
    subset='training',
    seed=123,
    image_size=(180, 180),
    batch_size=32
)

# Load validation data
val_ds = image_dataset_from_directory(
    'data/train',
    validation_split=0.2,
    subset='validation',
    seed=123,
    image_size=(180, 180),
    batch_size=32
)

"""
6.2 BUILDING EFFICIENT DATA PIPELINES
------------------------------------
Key optimizations for performance:
- cache(): Keep data in memory after first load
- prefetch(): Overlap data preprocessing with model training
- map(): Apply transformations in parallel
"""

# Configure dataset for performance
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Apply data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

# Create augmented dataset
augmented_train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y)
)

"""
6.3 CUSTOM DATA PIPELINE WITH tf.data
------------------------------------
For full control, build pipelines from scratch
"""

def load_and_preprocess_image(path, label):
    """Load and preprocess a single image"""
    # Read image file
    image = tf.io.read_file(path)
    # Decode JPEG
    image = tf.image.decode_jpeg(image, channels=3)
    # Resize to target size
    image = tf.image.resize(image, [180, 180])
    # Normalize to [0,1]
    image = image / 255.0
    return image, label

# Create dataset from file paths
file_paths = tf.data.Dataset.list_files('data/train/*/*.jpg')
# Shuffle and batch
dataset = file_paths.map(load_and_preprocess_image, num_parallel_calls=AUTOTUNE)
dataset = dataset.shuffle(1000).batch(32).prefetch(AUTOTUNE)

"""
6.4 COMPLETE TRAINING PIPELINE EXAMPLE
-------------------------------------
Putting it all together
"""

def create_image_model(num_classes):
    """Create CNN for image classification"""
    model = tf.keras.Sequential([
        # First convolutional block
        tf.keras.layers.Conv2D(32, 3, activation='relu', input_shape=(180, 180, 3)),
        tf.keras.layers.MaxPooling2D(),
        
        # Second convolutional block
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        
        # Third convolutional block
        tf.keras.layers.Conv2D(128, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(),
        
        # Dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Train the model
model = create_image_model(num_classes=5)  # Assuming 5 classes
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# ============================================================================
# APPENDIX: QUICK REFERENCE
# ============================================================================

"""
COMMON ACTIVATION FUNCTIONS:
- ReLU: max(0, x) - Most common for hidden layers
- Sigmoid: 1/(1+e^-x) - For binary classification outputs
- Softmax: e^x_i / sum(e^x) - For multi-class outputs
- Tanh: Range [-1, 1] - Sometimes used in RNNs

COMMON LOSS FUNCTIONS:
- Classification: categorical_crossentropy, sparse_categorical_crossentropy, binary_crossentropy
- Regression: mean_squared_error, mean_absolute_error

COMMON OPTIMIZERS:
- Adam: Adaptive learning rate, good default choice
- SGD: Stochastic gradient descent with momentum
- RMSprop: Good for RNNs

COMMON METRICS:
- accuracy: For classification
- mean_absolute_error: For regression
- precision, recall, f1-score: For imbalanced classification

DATA PIPELINE BEST PRACTICES:
1. Always normalize input data (scale to [0,1] or standardize)
2. Use validation_split or separate validation data
3. Shuffle training data
4. Use batch processing
5. Cache and prefetch for performance
6. Apply data augmentation for images
7. Use early stopping to prevent overfitting

MODEL SAVING & LOADING:
# Save model
model.save('my_model.keras')

# Load model
loaded_model = tf.keras.models.load_model('my_model.keras')

TROUBLESHOOTING TIPS:
1. Low accuracy: Try more epochs, more layers, different optimizer
2. Overfitting: Add dropout, regularization, data augmentation
3. Slow training: Use smaller batch size, simpler model
4. Memory errors: Reduce batch size, use smaller images
5. Loss not decreasing: Check learning rate, data preprocessing
"""

# ============================================================================
# PRACTICE EXERCISES
# ============================================================================

"""
EXERCISE 1: Build a classifier for handwritten digits
- Use MNIST dataset
- Achieve >98% accuracy
- Experiment with different architectures

EXERCISE 2: Create a regression model for house prices
- Use Boston Housing dataset
- Normalize features
- Compare linear vs DNN performance

EXERCISE 3: Sentiment analysis on custom text data
- Create your own text dataset
- Implement text preprocessing pipeline
- Build and evaluate model

EXERCISE 4: Image classifier with data augmentation
- Load custom image dataset
- Apply augmentation techniques
- Use transfer learning for better performance

SOLUTION HINTS:
# Exercise 1 Solution Structure
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28,28)),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Exercise 4 - Transfer Learning
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(180,180,3),
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False  # Freeze base model layers
"""

print("\n" + "="*80)
print("TENSORFLOW LEARNING GUIDE COMPLETE")
print("="*80)
print("\nNext steps:")
print("1. Practice with the exercises above")
print("2. Try transfer learning with pre-trained models")
print("3. Explore TensorFlow Hub for pre-trained models")
print("4. Learn about TensorFlow Serving for deployment")
print("5. Study advanced topics: RNNs, Transformers, GANs")
```
```python
"""
================================================================================
TENSORFLOW 2.x COMPLETE LEARNING GUIDE
================================================================================
Based on official TensorFlow documentation
Organized as 8 progressive modules for systematic learning
================================================================================
"""

# ============================================================================
# MODULE 1: TENSORFLOW FUNDAMENTALS
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand tensors (multi-dimensional arrays)
- Master basic tensor operations
- Utilize GPU acceleration
- Build data pipelines with tf.data

1.1 TENSORS - THE BUILDING BLOCKS
---------------------------------
Tensors are like NumPy arrays but:
- Can run on GPUs/TPUs
- Are immutable (can't be changed after creation)
- Support automatic differentiation
"""

import tensorflow as tf
import numpy as np

# Creating tensors
scalar = tf.constant(42)                    # 0-dimensional
vector = tf.constant([1, 2, 3])             # 1-dimensional
matrix = tf.constant([[1, 2], [3, 4]])      # 2-dimensional
tensor_3d = tf.constant([[[1,2],[3,4]], [[5,6],[7,8]]])  # 3-dimensional

# Basic operations (auto GPU-accelerated)
print(tf.add(1, 2))                         # Addition
print(tf.multiply([1,2,3], 2))              # Element-wise multiplication
print(tf.matmul(matrix, matrix))            # Matrix multiplication
print(tf.reduce_sum([1,2,3]))               # Sum all elements

# Shape and dtype inspection
print(f"Shape: {matrix.shape}")             # (2, 2)
print(f"Data type: {matrix.dtype}")         # int32

# NumPy interoperability
numpy_array = np.array([1,2,3])
tensor = tf.constant(numpy_array)           # NumPy -> Tensor
back_to_numpy = tensor.numpy()              # Tensor -> NumPy

"""
1.2 GPU ACCELERATION
-------------------
TensorFlow automatically uses GPUs when available
"""

# Check available GPUs
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")

# Explicit device placement
with tf.device('/GPU:0'):                    # Force GPU usage
    gpu_tensor = tf.random.normal([1000, 1000])
    result = tf.matmul(gpu_tensor, gpu_tensor)

with tf.device('/CPU:0'):                    # Force CPU usage
    cpu_tensor = tf.random.normal([1000, 1000])
    result = tf.matmul(cpu_tensor, cpu_tensor)

"""
1.3 tf.data.Dataset - EFFICIENT DATA PIPELINES
--------------------------------------------
Essential for handling large datasets efficiently
"""

# Create datasets from various sources
from_tensors = tf.data.Dataset.from_tensor_slices([1,2,3,4,5])
from_range = tf.data.Dataset.range(100)
from_files = tf.data.TextLineDataset('file.txt')

# Transformations (lazy evaluation)
dataset = tf.data.Dataset.range(100)
dataset = dataset.map(lambda x: x * x)      # Square each element
dataset = dataset.shuffle(50)                # Random shuffle
dataset = dataset.batch(10)                  # Create batches
dataset = dataset.prefetch(tf.data.AUTOTUNE) # Optimize performance

# Iterate through dataset
for batch in dataset.take(3):                # Take first 3 batches
    print(batch.numpy())

# ============================================================================
# MODULE 2: CUSTOM LAYERS AND MODELS
# ============================================================================
"""
LEARNING OBJECTIVES:
- Create custom neural network layers
- Build complex models by composing layers
- Understand the Layer and Model classes
- Implement custom forward pass logic

2.1 STANDARD KERAS LAYERS
-------------------------
TensorFlow provides many pre-built layers:
- Dense: Fully connected layer
- Conv2D: 2D convolution (images)
- LSTM: Long Short-Term Memory (sequences)
- BatchNormalization: Normalize activations
- Dropout: Prevent overfitting
- Flatten: Reshape multidimensional to 1D
"""

# Standard layer usage
dense_layer = tf.keras.layers.Dense(units=128, activation='relu')
conv_layer = tf.keras.layers.Conv2D(filters=32, kernel_size=3, activation='relu')
lstm_layer = tf.keras.layers.LSTM(units=64)
dropout = tf.keras.layers.Dropout(rate=0.5)

# Layers are callable
input_tensor = tf.random.normal([32, 784])  # Batch of 32, 784 features
output = dense_layer(input_tensor)
print(f"Output shape: {output.shape}")       # (32, 128)

"""
2.2 CUSTOM LAYERS
----------------
Extend tf.keras.Layer for complete control
"""

class MyDenseLayer(tf.keras.layers.Layer):
    def __init__(self, units):
        super().__init__()
        self.units = units
    
    def build(self, input_shape):              # Called first time layer is used
        # Create trainable weights
        self.w = self.add_weight(
            shape=(input_shape[-1], self.units),
            initializer='random_normal',
            trainable=True
        )
        self.b = self.add_weight(
            shape=(self.units,),
            initializer='zeros',
            trainable=True
        )
    
    def call(self, inputs):                    # Forward pass
        return tf.matmul(inputs, self.w) + self.b

# Usage
custom_layer = MyDenseLayer(64)
x = tf.random.normal([32, 100])
output = custom_layer(x)
print(f"Custom layer output: {output.shape}")

"""
2.3 CUSTOM MODELS
----------------
Extend tf.keras.Model for complete model control
"""

class ResNetBlock(tf.keras.Model):
    def __init__(self, filters, kernel_size=3):
        super().__init__()
        self.conv1 = tf.keras.layers.Conv2D(filters, kernel_size, padding='same')
        self.bn1 = tf.keras.layers.BatchNormalization()
        self.conv2 = tf.keras.layers.Conv2D(filters, kernel_size, padding='same')
        self.bn2 = tf.keras.layers.BatchNormalization()
    
    def call(self, inputs, training=False):
        # Forward pass with residual connection
        x = self.conv1(inputs)
        x = self.bn1(x, training=training)
        x = tf.nn.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        
        # Add residual (skip connection)
        x += inputs
        return tf.nn.relu(x)

# Sequential models (simpler)
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation='softmax')
])

# ============================================================================
# MODULE 3: CUSTOM TRAINING LOOPS
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand gradient tape for automatic differentiation
- Implement custom training loops
- Track metrics during training
- Create custom loss functions

3.1 GRADIENTTAPE - AUTOMATIC DIFFERENTIATION
-------------------------------------------
Records operations for automatic gradient computation
"""

# Basic gradient computation
x = tf.Variable(3.0)                          # Variables track gradients
with tf.GradientTape() as tape:
    y = x ** 2                                # y = x²

gradient = tape.gradient(y, x)                # dy/dx = 2x = 6
print(f"Gradient of x² at x=3: {gradient.numpy()}")

# Gradients for multiple variables
w = tf.Variable(5.0)
b = tf.Variable(2.0)
with tf.GradientTape() as tape:
    loss = (w * 3 + b) ** 2                   # Loss function

gradients = tape.gradient(loss, [w, b])       # Gradients for both
print(f"dw: {gradients[0].numpy()}, db: {gradients[1].numpy()}")

"""
3.2 COMPLETE CUSTOM TRAINING LOOP
-------------------------------
Full control over training process
"""

# Prepare dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784) / 255.0
x_test = x_test.reshape(-1, 784) / 255.0

# Convert to tf.data.Dataset
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(10000).batch(32)

# Simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10)
])

# Optimizer and loss function
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Metrics for tracking
train_loss = tf.keras.metrics.Mean()
train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy()

# Custom training loop
epochs = 5
for epoch in range(epochs):
    # Reset metrics at start of epoch
    train_loss.reset_state()
    train_accuracy.reset_state()
    
    for batch, (x_batch, y_batch) in enumerate(train_dataset):
        with tf.GradientTape() as tape:
            # Forward pass
            logits = model(x_batch, training=True)
            loss = loss_fn(y_batch, logits)
        
        # Backward pass
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        # Update metrics
        train_loss(loss)
        train_accuracy(y_batch, logits)
    
    print(f"Epoch {epoch+1}: Loss: {train_loss.result():.4f}, "
          f"Accuracy: {train_accuracy.result():.4f}")

"""
3.3 CUSTOM LOSS FUNCTIONS
------------------------
Create domain-specific loss functions
"""

def huber_loss(y_true, y_pred, delta=1.0):
    """Huber loss - less sensitive to outliers than MSE"""
    error = y_true - y_pred
    abs_error = tf.abs(error)
    
    quadratic = tf.minimum(abs_error, delta)
    linear = abs_error - quadratic
    
    return 0.5 * quadratic**2 + delta * linear

# Use custom loss in training
model.compile(optimizer='adam', loss=huber_loss)

# ============================================================================
# MODULE 4: WORKING WITH CSV DATA
# ============================================================================
"""
LEARNING OBJECTIVES:
- Load CSV data efficiently
- Handle mixed data types (numeric + categorical)
- Build preprocessing pipelines
- Use tf.data for large CSV files

4.1 LOADING CSV DATA WITH PANDAS
-------------------------------
Simple approach for small datasets
"""

import pandas as pd

# Load Titanic dataset
url = "https://storage.googleapis.com/tf-datasets/titanic/train.csv"
titanic = pd.read_csv(url)

# Split features and labels
features = titanic.copy()
labels = features.pop('survived')

# Convert to numpy array
features_array = features[['age', 'fare']].to_numpy()

# Build simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=[2]),
    tf.keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(features_array, labels, epochs=10)

"""
4.2 HANDLING MIXED DATA TYPES
---------------------------
Different preprocessing for numeric vs categorical
"""

# Separate numeric and categorical columns
numeric_features = ['age', 'fare']
categorical_features = ['sex', 'class']

# Create preprocessing layers
normalizer = tf.keras.layers.Normalization()
normalizer.adapt(features[numeric_features].to_numpy())

# String lookup for categories
lookup = tf.keras.layers.StringLookup(vocabulary=features['sex'].unique())

# Combined preprocessing model
inputs = {}
for name in numeric_features:
    inputs[name] = tf.keras.Input(shape=(1,), name=name, dtype=tf.float32)
for name in categorical_features:
    inputs[name] = tf.keras.Input(shape=(1,), name=name, dtype=tf.string)

# Process numeric features
numeric_inputs = [inputs[name] for name in numeric_features]
numeric_concat = tf.keras.layers.Concatenate()(numeric_inputs)
normalized = normalizer(numeric_concat)

# Process categorical features
categorical_outputs = []
for name in categorical_features:
    encoded = lookup(inputs[name])
    one_hot = tf.keras.layers.CategoryEncoding(
        num_tokens=lookup.vocabulary_size(), output_mode='one_hot'
    )(encoded)
    categorical_outputs.append(one_hot)

# Combine all features
all_features = tf.keras.layers.Concatenate()([normalized] + categorical_outputs)

# Final model
output = tf.keras.layers.Dense(1, activation='sigmoid')(all_features)
model = tf.keras.Model(inputs=inputs, outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Convert pandas DataFrame to dictionary for training
features_dict = {name: features[name].values for name in features.columns}
model.fit(features_dict, labels, epochs=10)

"""
4.3 EFFICIENT CSV LOADING WITH TF.DATA
------------------------------------
Best for large datasets that don't fit in memory
"""

# Create dataset from CSV file
dataset = tf.data.experimental.make_csv_dataset(
    url,
    batch_size=32,
    label_name='survived',
    num_epochs=1,
    shuffle=True,
    shuffle_buffer_size=1000
)

# Apply preprocessing in the pipeline
def preprocess(features, label):
    # Extract and normalize numeric features
    age = tf.cast(features['age'], tf.float32)
    fare = tf.cast(features['fare'], tf.float32)
    numeric = tf.stack([age, fare], axis=1)
    
    # Normalize
    numeric = (numeric - tf.reduce_mean(numeric, axis=0)) / tf.math.reduce_std(numeric, axis=0)
    
    return numeric, label

dataset = dataset.map(preprocess).prefetch(tf.data.AUTOTUNE)

# Train with tf.data pipeline
model.fit(dataset, epochs=10)

# ============================================================================
# MODULE 5: IMAGE DATA LOADING AND PREPROCESSING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Load image datasets from directories
- Apply data augmentation
- Build efficient image pipelines
- Use transfer learning

5.1 LOADING IMAGES FROM DISK
---------------------------
Organize images in subdirectories by class
"""

from tensorflow.keras.preprocessing import image_dataset_from_directory

# Directory structure:
# train/
#   cats/
#     cat1.jpg, cat2.jpg, ...
#   dogs/
#     dog1.jpg, dog2.jpg, ...

train_ds = image_dataset_from_directory(
    'path/to/train',
    validation_split=0.2,
    subset='training',
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

val_ds = image_dataset_from_directory(
    'path/to/train',
    validation_split=0.2,
    subset='validation',
    seed=123,
    image_size=(224, 224),
    batch_size=32
)

# Get class names
class_names = train_ds.class_names
print(f"Classes: {class_names}")

"""
5.2 DATA AUGMENTATION
-------------------
Create variations to prevent overfitting
"""

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),     # Mirror images
    tf.keras.layers.RandomRotation(0.1),           # Rotate up to 10%
    tf.keras.layers.RandomZoom(0.1),               # Zoom in/out
    tf.keras.layers.RandomContrast(0.2),           # Adjust contrast
])

# Apply augmentation to training data only
augmented_train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y)
)

"""
5.3 BUILDING CNN MODELS
---------------------
Convolutional Neural Networks for image classification
"""

def create_cnn_model(num_classes):
    model = tf.keras.Sequential([
        # Normalize pixel values to [0,1]
        tf.keras.layers.Rescaling(1./255, input_shape=(224, 224, 3)),
        
        # Data augmentation (only for training)
        data_augmentation,
        
        # First convolutional block
        tf.keras.layers.Conv2D(32, 3, activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),
        
        # Second block
        tf.keras.layers.Conv2D(64, 3, activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),
        
        # Third block
        tf.keras.layers.Conv2D(128, 3, activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D(),
        
        # Dense layers
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# Train the model
model = create_cnn_model(len(class_names))
history = model.fit(
    augmented_train_ds,
    validation_data=val_ds,
    epochs=10
)

"""
5.4 TRANSFER LEARNING
-------------------
Use pre-trained models for better performance
"""

# Load pre-trained model
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,          # Remove classification head
    weights='imagenet'          # Pre-trained on ImageNet
)

# Freeze base model layers
base_model.trainable = False

# Add custom classification head
transfer_model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255, input_shape=(224, 224, 3)),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(class_names), activation='softmax')
])

transfer_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Fine-tune (train only the new layers)
history = transfer_model.fit(train_ds, validation_data=val_ds, epochs=5)

# Optional: Unfreeze some base layers for fine-tuning
base_model.trainable = True
fine_tune_at = 100  # Fine-tune from this layer onward

for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# Continue training with lower learning rate
transfer_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ============================================================================
# MODULE 6: PREVENTING OVERFITTING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Identify overfitting in models
- Apply regularization techniques
- Use early stopping
- Implement data augmentation

6.1 RECOGNIZING OVERFITTING
-------------------------
Overfitting: Model performs well on training data but poorly on validation
"""

# Signs of overfitting in training logs:
# - Training loss keeps decreasing
# - Validation loss starts increasing
# - Large gap between training and validation accuracy

"""
6.2 REGULARIZATION TECHNIQUES
--------------------------
1. L2 Regularization (Weight Decay)
   Penalizes large weights by adding sum of squares to loss
"""

# Apply L2 regularization to layers
regularized_model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu',
                         kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.Dense(512, activation='relu',
                         kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.Dense(10, activation='softmax')
])

"""
2. Dropout
   Randomly drops neurons during training
"""

dropout_model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),           # 50% dropout rate
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])

"""
3. Early Stopping
   Stop training when validation performance stops improving
"""

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',      # Monitor validation loss
    patience=5,              # Stop after 5 epochs without improvement
    restore_best_weights=True  # Restore best model
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=100,
    callbacks=[early_stopping]
)

"""
4. Batch Normalization
   Normalize layer inputs, reduces internal covariate shift
"""

bn_model = tf.keras.Sequential([
    tf.keras.layers.Dense(512),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.Dropout(0.3),
    
    tf.keras.layers.Dense(256),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.Dropout(0.3),
    
    tf.keras.layers.Dense(10, activation='softmax')
])

"""
5. Data Augmentation (for images)
   Create variations of training images
"""

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
    tf.keras.layers.RandomContrast(0.2),
])

# Apply augmentation only to training data
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

# ============================================================================
# MODULE 7: TEXT DATA PROCESSING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Load text data from directories
- Tokenize and vectorize text
- Build text classification models
- Use pre-trained embeddings

7.1 LOADING TEXT DATA
-------------------
Organize text files by category
"""

from tensorflow.keras.preprocessing import text_dataset_from_directory

# Directory structure:
# train/
#   positive/
#     review1.txt, review2.txt, ...
#   negative/
#     review1.txt, review2.txt, ...

train_ds = text_dataset_from_directory(
    'path/to/train',
    batch_size=32,
    validation_split=0.2,
    subset='training',
    seed=123
)

val_ds = text_dataset_from_directory(
    'path/to/train',
    batch_size=32,
    validation_split=0.2,
    subset='validation',
    seed=123
)

"""
7.2 TEXT VECTORIZATION
-------------------
Convert text strings to numbers for model input
"""

# TextVectorization layer handles standardization, tokenization, and vectorization
max_features = 10000
sequence_length = 250

vectorize_layer = tf.keras.layers.TextVectorization(
    max_tokens=max_features,
    output_mode='int',           # Output integer indices
    output_sequence_length=sequence_length,
    standardize='lower_and_strip_punctuation'
)

# Adapt the layer to your dataset (builds vocabulary)
train_text = train_ds.map(lambda text, label: text)
vectorize_layer.adapt(train_text)

# View vocabulary
vocabulary = vectorize_layer.get_vocabulary()
print(f"Vocabulary size: {len(vocabulary)}")
print(f"First 10 words: {vocabulary[:10]}")

"""
7.3 TEXT CLASSIFICATION MODELS
---------------------------
Approach 1: Bag of words with binary vectors
"""

# Binary vectorization (multi-hot encoding)
binary_vectorizer = tf.keras.layers.TextVectorization(
    max_tokens=max_features,
    output_mode='binary'
)
binary_vectorizer.adapt(train_text)

binary_model = tf.keras.Sequential([
    binary_vectorizer,
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')  # Binary classification
])

binary_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

"""
Approach 2: Embedding + Conv1D
   Preserves word order information
"""

embedding_model = tf.keras.Sequential([
    vectorize_layer,
    tf.keras.layers.Embedding(max_features + 1, 64, mask_zero=True),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Conv1D(64, 5, activation='relu'),
    tf.keras.layers.GlobalMaxPooling1D(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

embedding_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

"""
7.4 USING PRE-TRAINED EMBEDDINGS
------------------------------
TensorFlow Hub provides pre-trained text embeddings
"""

import tensorflow_hub as hub

# Universal Sentence Encoder
embed = hub.KerasLayer(
    "https://tfhub.dev/google/universal-sentence-encoder/4",
    input_shape=[],
    dtype=tf.string,
    trainable=False
)

hub_model = tf.keras.Sequential([
    embed,
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

hub_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Train on raw strings (no preprocessing needed!)
history = hub_model.fit(train_ds, validation_data=val_ds, epochs=10)

# ============================================================================
# MODULE 8: MODEL SAVING, LOADING, AND DEPLOYMENT
# ============================================================================
"""
LEARNING OBJECTIVES:
- Save models in different formats
- Load saved models for inference
- Deploy models to production
- Handle custom objects

8.1 SAVING MODELS
---------------
Multiple formats for different use cases
"""

# Method 1: Save entire model (architecture + weights + optimizer state)
model.save('my_model.keras')                     # New Keras v3 format
model.save('my_model', save_format='tf')         # SavedModel format
model.save('my_model.h5')                        # Legacy HDF5 format

# Method 2: Save only weights (smaller file, need architecture to reload)
model.save_weights('model_weights.h5')

# Method 3: Save checkpoint during training
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    'checkpoint.ckpt',
    save_weights_only=True,
    save_best_only=True,
    monitor='val_accuracy'
)

model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=[checkpoint_callback])

"""
8.2 LOADING MODELS
---------------
Restore saved models
"""

# Load full model
loaded_model = tf.keras.models.load_model('my_model.keras')

# Load weights (must have same architecture)
new_model = create_model()                       # Same architecture
new_model.load_weights('model_weights.h5')

# Load from checkpoint
latest_checkpoint = tf.train.latest_checkpoint('.')
model.load_weights(latest_checkpoint)

"""
8.3 SAVING CUSTOM OBJECTS
-----------------------
Need special handling for custom layers
"""

class CustomLayer(tf.keras.layers.Layer):
    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
    
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units),
                                initializer='random_normal')
        self.b = self.add_weight(shape=(self.units,), initializer='zeros')
    
    def call(self, inputs):
        return tf.matmul(inputs, self.w) + self.b
    
    def get_config(self):                         # Required for saving
        config = super().get_config()
        config.update({'units': self.units})
        return config

# Register custom layer
tf.keras.utils.register_keras_serializable()(CustomLayer)

# Save and load with custom objects
model.save('custom_model.keras')
loaded_model = tf.keras.models.load_model('custom_model.keras')

"""
8.4 EXPORT FOR PRODUCTION
-----------------------
Create models that accept raw inputs
"""

# Include preprocessing in the model for easier deployment
export_model = tf.keras.Sequential([
    vectorize_layer,          # Text preprocessing
    model,                    # Your trained model
    tf.keras.layers.Activation('sigmoid')  # Optional: convert logits to probabilities
])

# Test on raw strings
predictions = export_model.predict(["This movie was great!", "Terrible film!"])

# Save for production
export_model.save('production_model.keras')

# Load and use in production
prod_model = tf.keras.models.load_model('production_model.keras')
result = prod_model.predict(["New review text"])

# Convert to TensorFlow Lite for mobile devices
converter = tf.lite.TFLiteConverter.from_keras_model(prod_model)
tflite_model = converter.convert()

with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

# ============================================================================
# APPENDIX: BEST PRACTICES & QUICK REFERENCE
# ============================================================================

"""
DATA PIPELINE BEST PRACTICES:
----------------------------
1. Always normalize/standardize input data
2. Use Dataset.cache() for datasets that fit in memory
3. Use Dataset.prefetch() to overlap preprocessing and training
4. Shuffle training data but not validation/test data
5. Use batch() for efficient processing
6. Set num_parallel_calls in map() for parallel processing

TRAINING BEST PRACTICES:
-----------------------
1. Start with simple model, increase complexity gradually
2. Monitor both training and validation metrics
3. Use early stopping to prevent overfitting
4. Implement learning rate scheduling
5. Save checkpoints during training
6. Use cross-validation for small datasets

COMMON ACTIVATION FUNCTIONS:
---------------------------
- relu: ReLU(x) = max(0, x) - Most common for hidden layers
- sigmoid: 1/(1+e^-x) - Binary classification outputs
- softmax: e^x_i / sum(e^x) - Multi-class classification
- tanh: Range [-1, 1] - Sometimes in RNNs
- linear: f(x)=x - Regression outputs

COMMON LOSS FUNCTIONS:
---------------------
Classification:
- categorical_crossentropy: Multi-class, one-hot labels
- sparse_categorical_crossentropy: Multi-class, integer labels
- binary_crossentropy: Binary classification

Regression:
- mean_squared_error (MSE): Sensitive to outliers
- mean_absolute_error (MAE): Robust to outliers
- huber_loss: Combination of MSE and MAE

COMMON OPTIMIZERS:
----------------
- Adam: Adaptive learning rate, good default choice
- SGD: Stochastic gradient descent with momentum
- RMSprop: Good for RNNs
- AdamW: Adam with weight decay

EVALUATION METRICS:
-----------------
- accuracy: Classification accuracy
- precision, recall, f1_score: For imbalanced datasets
- AUC: Area under ROC curve
- mean_absolute_error: Regression
- mean_squared_error: Regression

TROUBLESHOOTING GUIDE:
--------------------
Problem: Loss not decreasing
  - Check learning rate (try smaller/larger)
  - Verify data preprocessing (normalization)
  - Simplify model architecture

Problem: Overfitting
  - Add dropout layers
  - Add L1/L2 regularization
  - Reduce model size
  - Add data augmentation
  - Increase training data

Problem: Underfitting
  - Increase model capacity (more layers/neurons)
  - Train for more epochs
  - Reduce regularization
  - Check for data quality issues

Problem: Slow training
  - Use GPU if available
  - Increase batch size
  - Simplify model
  - Use mixed precision training
  - Enable XLA compilation

Problem: Out of memory
  - Reduce batch size
  - Use smaller image sizes
  - Use tf.data.Dataset.cache()
  - Use model pruning/quantization
"""

print("=" * 80)
print("TENSORFLOW LEARNING GUIDE COMPLETE")
print("=" * 80)
print("\n✅ 8 comprehensive modules covered:")
print("  1. TensorFlow Fundamentals")
print("  2. Custom Layers and Models")
print("  3. Custom Training Loops")
print("  4. Working with CSV Data")
print("  5. Image Data Loading and Preprocessing")
print("  6. Preventing Overfitting")
print("  7. Text Data Processing")
print("  8. Model Saving, Loading, and Deployment")
print("\n📚 Ready to build production-ready TensorFlow models!")
```
```python
"""
================================================================================
TENSORFLOW 2.x COMPLETE LEARNING GUIDE
================================================================================
Based on official TensorFlow documentation
Organized as 6 progressive modules for systematic learning
Total: ~1200 lines of condensed, actionable content
================================================================================
"""

# ============================================================================
# MODULE 1: TENSORFLOW FUNDAMENTALS & FIRST NEURAL NETWORK
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand tensors (multi-dimensional arrays)
- Master basic tensor operations
- Build first neural network with Keras Sequential API
- Train and evaluate on MNIST dataset
"""

import tensorflow as tf
import numpy as np

# 1.1 TENSORS - THE BUILDING BLOCKS
# ---------------------------------
# Tensors are like NumPy arrays but run on GPUs and are immutable

# Creating tensors
scalar = tf.constant(42)                    # 0-dimensional
vector = tf.constant([1, 2, 3])             # 1-dimensional  
matrix = tf.constant([[1, 2], [3, 4]])      # 2-dimensional

# Basic operations (auto GPU-accelerated)
print(tf.add(1, 2))                         # Addition
print(tf.multiply([1,2,3], 2))              # Element-wise multiplication
print(tf.matmul(matrix, matrix))            # Matrix multiplication
print(tf.reduce_sum([1,2,3]))               # Sum all elements

# Shape and dtype inspection
print(f"Shape: {matrix.shape}")             # (2, 2)
print(f"Data type: {matrix.dtype}")         # int32

# NumPy interoperability
numpy_array = np.array([1,2,3])
tensor = tf.constant(numpy_array)           # NumPy -> Tensor
back_to_numpy = tensor.numpy()              # Tensor -> NumPy

# 1.2 GPU ACCELERATION
# -------------------
# TensorFlow automatically uses GPUs when available

# Check available GPUs
gpus = tf.config.list_physical_devices('GPU')
print(f"GPUs available: {len(gpus)}")

# Explicit device placement
with tf.device('/GPU:0'):                   # Force GPU usage
    gpu_tensor = tf.random.normal([1000, 1000])
    result = tf.matmul(gpu_tensor, gpu_tensor)

# 1.3 YOUR FIRST NEURAL NETWORK - MNIST
# -------------------------------------
# Load dataset (60k training, 10k test images)
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize pixel values from 0-255 to 0-1
x_train = x_train / 255.0
x_test = x_test / 255.0

# Build model architecture
model = tf.keras.Sequential([
    tf.keras.layers.Flatten(input_shape=(28, 28)),  # 28x28 -> 784
    tf.keras.layers.Dense(128, activation='relu'),   # Hidden layer
    tf.keras.layers.Dropout(0.2),                    # Prevent overfitting
    tf.keras.layers.Dense(10)                        # Output layer (10 digits)
])

# Compile with optimizer, loss, and metrics
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Train for 5 epochs
model.fit(x_train, y_train, epochs=5)

# Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print(f"Test accuracy: {test_acc:.4f}")

"""
KEY CONCEPTS EXPLAINED:
- Epoch: One complete pass through the entire training dataset
- Batch: Subset of data processed before model weights are updated
- Loss function: Measures how wrong predictions are
- Optimizer: Algorithm that adjusts weights to minimize loss
- Activation function: Adds non-linearity (ReLU, Sigmoid, Tanh)
- Overfitting: Model memorizes training data but fails on new data
"""

# ============================================================================
# MODULE 2: IMAGE CLASSIFICATION WITH CNN
# ============================================================================
"""
LEARNING OBJECTIVES:
- Build Convolutional Neural Networks (CNNs)
- Load image datasets from directories
- Apply data augmentation
- Prevent overfitting with dropout and regularization
"""

# 2.1 LOADING IMAGES FROM DISK
# ----------------------------
from tensorflow.keras.preprocessing import image_dataset_from_directory

# Directory structure:
# train/
#   class_a/
#     image1.jpg, image2.jpg, ...
#   class_b/
#     image1.jpg, image2.jpg, ...

train_ds = image_dataset_from_directory(
    'path/to/train',
    validation_split=0.2,
    subset='training',
    seed=123,
    image_size=(180, 180),
    batch_size=32
)

val_ds = image_dataset_from_directory(
    'path/to/train',
    validation_split=0.2,
    subset='validation',
    seed=123,
    image_size=(180, 180),
    batch_size=32
)

# Get class names
class_names = train_ds.class_names
print(f"Classes: {class_names}")

# 2.2 DATA AUGMENTATION
# --------------------
# Create variations to prevent overfitting
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip('horizontal'),     # Mirror images
    tf.keras.layers.RandomRotation(0.1),          # Rotate up to 10%
    tf.keras.layers.RandomZoom(0.1),              # Zoom in/out
    tf.keras.layers.RandomContrast(0.2),          # Adjust contrast
])

# Apply augmentation to training data only
augmented_train_ds = train_ds.map(
    lambda x, y: (data_augmentation(x, training=True), y)
)

# 2.3 CONVOLUTIONAL NEURAL NETWORK
# -------------------------------
# CNN architecture: Conv2D -> MaxPooling -> Conv2D -> MaxPooling -> Dense

model = tf.keras.Sequential([
    # Normalize pixel values to [0,1]
    tf.keras.layers.Rescaling(1./255, input_shape=(180, 180, 3)),
    
    # Data augmentation (only for training)
    data_augmentation,
    
    # First convolutional block
    tf.keras.layers.Conv2D(16, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    
    # Second block
    tf.keras.layers.Conv2D(32, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    
    # Third block
    tf.keras.layers.Conv2D(64, 3, padding='same', activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    
    # Dense layers for classification
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dropout(0.2),               # Prevent overfitting
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(class_names))      # Output layer
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Configure dataset for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Train the model
history = model.fit(train_ds, validation_data=val_ds, epochs=10)

# 2.4 PREVENTING OVERFITTING
# -------------------------
"""
Overfitting signs:
- Training loss keeps decreasing
- Validation loss starts increasing
- Large gap between training and validation accuracy

Solutions:
1. Data augmentation (shown above)
2. Dropout (shown above)
3. L2 Regularization
4. Early stopping
"""

# L2 Regularization example
regularized_model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation='relu',
                         kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Early stopping callback
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# Use in training
model.fit(train_ds, validation_data=val_ds, epochs=100, 
          callbacks=[early_stopping])

# ============================================================================
# MODULE 3: TRANSFER LEARNING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Use pre-trained models (MobileNetV2, ResNet, Inception)
- Apply feature extraction
- Fine-tune models for custom datasets
- Understand when to use each approach
"""

# 3.1 FEATURE EXTRACTION
# ---------------------
# Use pre-trained model as fixed feature extractor

# Load pre-trained model without top classification layer
IMG_SIZE = (160, 160)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=IMG_SIZE + (3,),
    include_top=False,           # Remove classification head
    weights='imagenet'           # Pre-trained on ImageNet
)

# Freeze base model layers (prevent training)
base_model.trainable = False

# Add custom classification head
inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
x = base_model(x, training=False)      # Important: training=False
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

model = tf.keras.Model(inputs, outputs)

# Compile and train (only the new layers train)
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

history = model.fit(train_ds, validation_data=val_ds, epochs=10)

# 3.2 FINE-TUNING
# --------------
# Unfreeze top layers and train together

# Unfreeze the base model
base_model.trainable = True

# Freeze all layers before a certain point
fine_tune_at = 100
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

# Recompile with lower learning rate
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # 10x lower
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Continue training
total_epochs = 20
initial_epochs = 10
history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=total_epochs,
    initial_epoch=initial_epochs
)

# 3.3 TENSORFLOW HUB (Easier transfer learning)
# --------------------------------------------
import tensorflow_hub as hub

# Load pre-trained model from TF Hub
feature_extractor_url = "https://tfhub.dev/google/tf2-preview/mobilenet_v2/feature_vector/4"
feature_extractor_layer = hub.KerasLayer(
    feature_extractor_url,
    input_shape=(224, 224, 3),
    trainable=False                    # Freeze for feature extraction
)

# Build model
model = tf.keras.Sequential([
    feature_extractor_layer,
    tf.keras.layers.Dense(num_classes)
])

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Train quickly (only the Dense layer trains)
history = model.fit(train_ds, validation_data=val_ds, epochs=10)

# ============================================================================
# MODULE 4: CUSTOM TRAINING LOOPS
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand GradientTape for automatic differentiation
- Implement custom training loops
- Create custom loss functions
- Track metrics during training
"""

# 4.1 GRADIENTTAPE - AUTOMATIC DIFFERENTIATION
# -------------------------------------------
# Records operations for automatic gradient computation

# Basic gradient computation
x = tf.Variable(3.0)                          # Variables track gradients
with tf.GradientTape() as tape:
    y = x ** 2                                # y = x²

gradient = tape.gradient(y, x)                # dy/dx = 2x = 6
print(f"Gradient of x² at x=3: {gradient.numpy()}")

# Gradients for multiple variables
w = tf.Variable(5.0)
b = tf.Variable(2.0)
with tf.GradientTape() as tape:
    loss = (w * 3 + b) ** 2

gradients = tape.gradient(loss, [w, b])
print(f"dw: {gradients[0].numpy()}, db: {gradients[1].numpy()}")

# 4.2 COMPLETE CUSTOM TRAINING LOOP
# --------------------------------
# Full control over training process

# Prepare dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(-1, 784) / 255.0
x_test = x_test.reshape(-1, 784) / 255.0

train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(10000).batch(32)

# Simple model
model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10)
])

# Optimizer and loss function
optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)
loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

# Metrics for tracking
train_loss = tf.keras.metrics.Mean()
train_accuracy = tf.keras.metrics.SparseCategoricalAccuracy()

# Custom training loop
epochs = 5
for epoch in range(epochs):
    train_loss.reset_state()
    train_accuracy.reset_state()
    
    for x_batch, y_batch in train_dataset:
        with tf.GradientTape() as tape:
            logits = model(x_batch, training=True)
            loss = loss_fn(y_batch, logits)
        
        gradients = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        
        train_loss(loss)
        train_accuracy(y_batch, logits)
    
    print(f"Epoch {epoch+1}: Loss: {train_loss.result():.4f}, "
          f"Accuracy: {train_accuracy.result():.4f}")

# 4.3 CUSTOM LOSS FUNCTIONS
# ------------------------
def huber_loss(y_true, y_pred, delta=1.0):
    """Less sensitive to outliers than MSE"""
    error = y_true - y_pred
    abs_error = tf.abs(error)
    
    quadratic = tf.minimum(abs_error, delta)
    linear = abs_error - quadratic
    
    return 0.5 * quadratic**2 + delta * linear

# Use custom loss
model.compile(optimizer='adam', loss=huber_loss)

# 4.4 CUSTOM METRICS
# -----------------
class F1Score(tf.keras.metrics.Metric):
    def __init__(self, name='f1_score', **kwargs):
        super().__init__(name=name, **kwargs)
        self.precision = tf.keras.metrics.Precision()
        self.recall = tf.keras.metrics.Recall()
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        self.precision.update_state(y_true, y_pred, sample_weight)
        self.recall.update_state(y_true, y_pred, sample_weight)
    
    def result(self):
        precision = self.precision.result()
        recall = self.recall.result()
        return 2 * ((precision * recall) / (precision + recall + tf.keras.backend.epsilon()))

# ============================================================================
# MODULE 5: DISTRIBUTED TRAINING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Train models on multiple GPUs
- Use MirroredStrategy for synchronous training
- Scale batch size and learning rate
- Save and load distributed models
"""

# 5.1 MULTI-GPU TRAINING WITH MIRROREDSTRATEGY
# ------------------------------------------
# Create strategy (auto-detects available GPUs)
strategy = tf.distribute.MirroredStrategy()
print(f'Number of devices: {strategy.num_replicas_in_sync}')

# Calculate global batch size
BATCH_SIZE_PER_REPLICA = 64
GLOBAL_BATCH_SIZE = BATCH_SIZE_PER_REPLICA * strategy.num_replicas_in_sync

# Prepare dataset (same code, just larger batch)
train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
train_dataset = train_dataset.shuffle(10000).batch(GLOBAL_BATCH_SIZE)

# Build and train within strategy scope
with strategy.scope():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_shape=(784,)),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(10)
    ])
    
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

# Train normally (strategy handles distribution)
model.fit(train_dataset, epochs=5)

# 5.2 SAVING AND LOADING DISTRIBUTED MODELS
# ---------------------------------------
# Save model
model.save('distributed_model.keras')

# Load without strategy (works normally)
loaded_model = tf.keras.models.load_model('distributed_model.keras')

# Load with strategy (for continued distributed training)
with strategy.scope():
    loaded_model = tf.keras.models.load_model('distributed_model.keras')
    loaded_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy')

# 5.3 CUSTOM TRAINING WITH DISTRIBUTION
# ------------------------------------
@tf.function
def distributed_train_step(dataset_inputs):
    per_replica_losses = strategy.run(train_step, args=(dataset_inputs,))
    return strategy.reduce(tf.distribute.ReduceOp.SUM, per_replica_losses, axis=None)

def train_step(inputs):
    images, labels = inputs
    with tf.GradientTape() as tape:
        predictions = model(images, training=True)
        loss = loss_fn(labels, predictions)
    
    gradients = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(gradients, model.trainable_variables))
    return loss

# Distributed training loop
for epoch in range(epochs):
    total_loss = 0.0
    num_batches = 0
    for x in train_dist_dataset:
        total_loss += distributed_train_step(x)
        num_batches += 1
    print(f'Epoch {epoch+1}, Loss: {total_loss / num_batches}')

# ============================================================================
# MODULE 6: MODEL SAVING, LOADING, AND DEPLOYMENT
# ============================================================================
"""
LEARNING OBJECTIVES:
- Save models in different formats
- Load saved models for inference
- Convert to TensorFlow Lite for mobile
- Handle custom objects
"""

# 6.1 SAVING MODELS
# ----------------
# Method 1: Save entire model (architecture + weights + optimizer)
model.save('my_model.keras')                     # Keras v3 format
model.save('my_model', save_format='tf')         # SavedModel format

# Method 2: Save only weights (smaller file)
model.save_weights('model_weights.h5')

# Method 3: Save checkpoint during training
checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    'checkpoint.ckpt',
    save_weights_only=True,
    save_best_only=True,
    monitor='val_accuracy'
)
model.fit(train_ds, validation_data=val_ds, epochs=10, callbacks=[checkpoint_callback])

# 6.2 LOADING MODELS
# -----------------
# Load full model
loaded_model = tf.keras.models.load_model('my_model.keras')

# Load weights (must have same architecture)
new_model = create_model()                       # Same architecture
new_model.load_weights('model_weights.h5')

# Load from checkpoint
latest_checkpoint = tf.train.latest_checkpoint('.')
model.load_weights(latest_checkpoint)

# 6.3 SAVING CUSTOM OBJECTS
# ------------------------
class CustomLayer(tf.keras.layers.Layer):
    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
    
    def build(self, input_shape):
        self.w = self.add_weight(shape=(input_shape[-1], self.units),
                                initializer='random_normal')
        self.b = self.add_weight(shape=(self.units,), initializer='zeros')
    
    def call(self, inputs):
        return tf.matmul(inputs, self.w) + self.b
    
    def get_config(self):                         # Required for saving
        config = super().get_config()
        config.update({'units': self.units})
        return config

# Register custom layer
tf.keras.utils.register_keras_serializable()(CustomLayer)

# Save and load with custom objects
model.save('custom_model.keras')
loaded_model = tf.keras.models.load_model('custom_model.keras')

# 6.4 EXPORT FOR PRODUCTION
# ------------------------
# Include preprocessing in the model
export_model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255, input_shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(32, 3, activation='relu'),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])

# Save for production
export_model.save('production_model.keras')

# Test on raw inputs
import numpy as np
sample_image = np.random.rand(1, 28, 28, 1)
predictions = export_model.predict(sample_image)

# 6.5 TENSORFLOW LITE (MOBILE/EDGE)
# --------------------------------
# Convert to TensorFlow Lite
converter = tf.lite.TFLiteConverter.from_keras_model(export_model)
tflite_model = converter.convert()

# Save the TFLite model
with open('model.tflite', 'wb') as f:
    f.write(tflite_model)

# Load and run TFLite model
interpreter = tf.lite.Interpreter(model_path='model.tflite')
interpreter.allocate_tensors()

# Get input/output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Run inference
interpreter.set_tensor(input_details[0]['index'], sample_image)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])

# 6.6 TENSORFLOW SERVING (SERVER DEPLOYMENT)
# ----------------------------------------
# Save in SavedModel format for serving
tf.saved_model.save(export_model, 'serving_model')

# The model can now be served with TensorFlow Serving
# Command: tensorflow_model_server --model_base_path=/path/to/serving_model

# ============================================================================
# APPENDIX: BEST PRACTICES & QUICK REFERENCE
# ============================================================================

"""
DATA PIPELINE BEST PRACTICES:
----------------------------
1. Always normalize/standardize input data
2. Use Dataset.cache() for datasets that fit in memory
3. Use Dataset.prefetch() to overlap preprocessing and training
4. Shuffle training data but not validation/test data
5. Use batch() for efficient processing
6. Set num_parallel_calls in map() for parallel processing

TRAINING BEST PRACTICES:
-----------------------
1. Start with simple model, increase complexity gradually
2. Monitor both training and validation metrics
3. Use early stopping to prevent overfitting
4. Implement learning rate scheduling
5. Save checkpoints during training
6. Use cross-validation for small datasets

COMMON ACTIVATION FUNCTIONS:
---------------------------
- relu: max(0, x) - Most common for hidden layers
- sigmoid: 1/(1+e^-x) - Binary classification outputs
- softmax: e^x_i / sum(e^x) - Multi-class classification
- tanh: Range [-1, 1] - Sometimes in RNNs

COMMON LOSS FUNCTIONS:
---------------------
Classification:
- categorical_crossentropy: Multi-class, one-hot labels
- sparse_categorical_crossentropy: Multi-class, integer labels
- binary_crossentropy: Binary classification

Regression:
- mean_squared_error (MSE): Sensitive to outliers
- mean_absolute_error (MAE): Robust to outliers
- huber_loss: Combination of MSE and MAE

COMMON OPTIMIZERS:
----------------
- Adam: Adaptive learning rate, good default choice
- SGD: Stochastic gradient descent with momentum
- RMSprop: Good for RNNs
- AdamW: Adam with weight decay

TROUBLESHOOTING GUIDE:
--------------------
Problem: Loss not decreasing
  - Check learning rate (try smaller/larger)
  - Verify data preprocessing (normalization)
  - Simplify model architecture

Problem: Overfitting
  - Add dropout layers
  - Add L1/L2 regularization
  - Reduce model size
  - Add data augmentation
  - Increase training data

Problem: Underfitting
  - Increase model capacity (more layers/neurons)
  - Train for more epochs
  - Reduce regularization
  - Check for data quality issues

Problem: Slow training
  - Use GPU if available
  - Increase batch size
  - Simplify model
  - Use mixed precision training
  - Enable XLA compilation

Problem: Out of memory
  - Reduce batch size
  - Use smaller image sizes
  - Use tf.data.Dataset.cache()
  - Use model pruning/quantization
"""

print("=" * 80)
print("TENSORFLOW COMPLETE LEARNING GUIDE")
print("=" * 80)
print("\n✅ 6 comprehensive modules covered:")
print("  1. TensorFlow Fundamentals & First Neural Network")
print("  2. Image Classification with CNN")
print("  3. Transfer Learning")
print("  4. Custom Training Loops")
print("  5. Distributed Training")
print("  6. Model Saving, Loading, and Deployment")
print("\n📚 Ready to build production-ready TensorFlow models!")
```
```python
"""
================================================================================
TENSORFLOW ADVANCED VISION & AUDIO LEARNING GUIDE
================================================================================
Based on official TensorFlow documentation
Organized as 6 progressive modules for systematic learning
Total: ~1200 lines of condensed, actionable content
================================================================================
"""

# ============================================================================
# MODULE 1: IMAGE SEGMENTATION WITH U-NET
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand image segmentation (pixel-level classification)
- Build U-Net architecture with pre-trained encoder
- Train segmentation models on Oxford-IIIT Pets dataset
- Handle class imbalance with sample weights
"""

import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow_examples.models.pix2pix import pix2pix

# 1.1 LOAD AND PREPROCESS SEGMENTATION DATA
# -----------------------------------------
# Dataset: Oxford-IIIT Pets (37 breeds, pixel-wise masks)
# Mask categories: 1=pet, 2=border, 3=surrounding

dataset, info = tfds.load('oxford_iiit_pet:3.*.*', with_info=True)

def normalize(input_image, input_mask):
    input_image = tf.cast(input_image, tf.float32) / 255.0
    input_mask -= 1  # Convert to 0,1,2
    return input_image, input_mask

def load_image(datapoint):
    input_image = tf.image.resize(datapoint['image'], (128, 128))
    input_mask = tf.image.resize(datapoint['segmentation_mask'], (128, 128),
                                 method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
    return normalize(input_image, input_mask)

# Create datasets
train_images = dataset['train'].map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
test_images = dataset['test'].map(load_image, num_parallel_calls=tf.data.AUTOTUNE)

# Data augmentation for segmentation (must apply same transform to both image and mask)
class Augment(tf.keras.layers.Layer):
    def __init__(self, seed=42):
        super().__init__()
        self.augment_inputs = tf.keras.layers.RandomFlip(mode="horizontal", seed=seed)
        self.augment_labels = tf.keras.layers.RandomFlip(mode="horizontal", seed=seed)
    
    def call(self, inputs, labels):
        inputs = self.augment_inputs(inputs)
        labels = self.augment_labels(labels)
        return inputs, labels

# Configure datasets
BATCH_SIZE = 64
train_batches = (train_images.cache().shuffle(1000).batch(BATCH_SIZE).repeat()
                 .map(Augment()).prefetch(tf.data.AUTOTUNE))
test_batches = test_images.batch(BATCH_SIZE)

# 1.2 BUILD U-NET MODEL
# --------------------
# Encoder: Pre-trained MobileNetV2 (frozen)
base_model = tf.keras.applications.MobileNetV2(input_shape=[128, 128, 3], include_top=False)

# Use intermediate layer outputs for skip connections
layer_names = [
    'block_1_expand_relu',   # 64x64
    'block_3_expand_relu',   # 32x32  
    'block_6_expand_relu',   # 16x16
    'block_13_expand_relu',  # 8x8
    'block_16_project',      # 4x4
]
base_model_outputs = [base_model.get_layer(name).output for name in layer_names]
down_stack = tf.keras.Model(inputs=base_model.input, outputs=base_model_outputs)
down_stack.trainable = False  # Freeze encoder

# Decoder: Upsample blocks from pix2pix
up_stack = [
    pix2pix.upsample(512, 3),  # 4x4 -> 8x8
    pix2pix.upsample(256, 3),  # 8x8 -> 16x16
    pix2pix.upsample(128, 3),  # 16x16 -> 32x32
    pix2pix.upsample(64, 3),   # 32x32 -> 64x64
]

def unet_model(output_channels):
    inputs = tf.keras.layers.Input(shape=[128, 128, 3])
    skips = down_stack(inputs)
    x = skips[-1]
    skips = reversed(skips[:-1])
    
    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = tf.keras.layers.Concatenate()([x, skip])
    
    last = tf.keras.layers.Conv2DTranspose(filters=output_channels, kernel_size=3, 
                                           strides=2, padding='same')
    return tf.keras.Model(inputs=inputs, outputs=last(x))

OUTPUT_CLASSES = 3
model = unet_model(output_channels=OUTPUT_CLASSES)

# 1.3 TRAIN THE MODEL
# ------------------
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Callback to visualize predictions during training
class DisplayCallback(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        # Show sample predictions (implementation omitted for brevity)
        pass

EPOCHS = 20
model_history = model.fit(train_batches, epochs=EPOCHS,
                          steps_per_epoch=info.splits['train'].num_examples // BATCH_SIZE,
                          validation_data=test_batches,
                          callbacks=[DisplayCallback()])

# 1.4 HANDLE CLASS IMBALANCE WITH SAMPLE WEIGHTS
# ---------------------------------------------
# When some classes appear more frequently (e.g., background vs object)
def add_sample_weights(image, label):
    class_weights = tf.constant([2.0, 2.0, 1.0])  # Higher weight for underrepresented classes
    class_weights = class_weights / tf.reduce_sum(class_weights)
    sample_weights = tf.gather(class_weights, indices=tf.cast(label, tf.int32))
    return image, label, sample_weights

# Train with weighted samples
weighted_model = unet_model(OUTPUT_CLASSES)
weighted_model.compile(optimizer='adam',
                       loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                       metrics=['accuracy'])
weighted_model.fit(train_batches.map(add_sample_weights), epochs=5)

# ============================================================================
# MODULE 2: TEXT CLASSIFICATION WITH KERAS
# ============================================================================
"""
LEARNING OBJECTIVES:
- Load text data from directories
- Use TextVectorization for preprocessing
- Build text classification models (binary and multi-class)
- Export models with preprocessing included
"""

# 2.1 LOAD TEXT DATA
# -----------------
# Dataset: IMDB movie reviews (50,000 reviews, binary sentiment)
from tensorflow.keras import layers, losses

# Load from directory structure: train/pos/ and train/neg/
raw_train_ds = tf.keras.utils.text_dataset_from_directory(
    'aclImdb/train',
    batch_size=32,
    validation_split=0.2,
    subset='training',
    seed=42
)

raw_val_ds = tf.keras.utils.text_dataset_from_directory(
    'aclImdb/train', batch_size=32, validation_split=0.2, subset='validation', seed=42
)

raw_test_ds = tf.keras.utils.text_dataset_from_directory('aclImdb/test', batch_size=32)

# 2.2 TEXT VECTORIZATION
# ---------------------
# Custom standardization to remove HTML tags
import re
import string

def custom_standardization(input_data):
    lowercase = tf.strings.lower(input_data)
    stripped_html = tf.strings.regex_replace(lowercase, '<br />', ' ')
    return tf.strings.regex_replace(stripped_html, '[%s]' % re.escape(string.punctuation), '')

max_features = 10000
sequence_length = 250

vectorize_layer = layers.TextVectorization(
    standardize=custom_standardization,
    max_tokens=max_features,
    output_mode='int',
    output_sequence_length=sequence_length
)

# Adapt the layer to build vocabulary
train_text = raw_train_ds.map(lambda x, y: x)
vectorize_layer.adapt(train_text)

# Apply vectorization to datasets
def vectorize_text(text, label):
    text = tf.expand_dims(text, -1)
    return vectorize_layer(text), label

train_ds = raw_train_ds.map(vectorize_text)
val_ds = raw_val_ds.map(vectorize_text)
test_ds = raw_test_ds.map(vectorize_text)

# 2.3 BINARY CLASSIFICATION MODEL
# ------------------------------
# Architecture: Embedding -> GlobalAveragePooling1D -> Dense
embedding_dim = 16

model = tf.keras.Sequential([
    layers.Embedding(max_features, embedding_dim),
    layers.Dropout(0.2),
    layers.GlobalAveragePooling1D(),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

model.compile(loss=losses.BinaryCrossentropy(),
              optimizer='adam',
              metrics=[tf.metrics.BinaryAccuracy(threshold=0.5)])

# Configure for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

history = model.fit(train_ds, validation_data=val_ds, epochs=10)

# 2.4 MULTI-CLASS CLASSIFICATION (Exercise)
# ----------------------------------------
# For Stack Overflow questions dataset with 4 tags (Python, CSharp, JavaScript, Java)
# Key changes from binary classification:
# - Dense(4) instead of Dense(1)
# - loss=SparseCategoricalCrossentropy(from_logits=True)
# - metrics=['accuracy']

multi_class_model = tf.keras.Sequential([
    layers.Embedding(max_features, embedding_dim),
    layers.Dropout(0.2),
    layers.GlobalAveragePooling1D(),
    layers.Dropout(0.2),
    layers.Dense(4)  # 4 output classes
])

multi_class_model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    optimizer='adam',
    metrics=['accuracy']
)

# 2.5 EXPORT MODEL WITH PREPROCESSING
# ----------------------------------
# Include TextVectorization in the model for production
export_model = tf.keras.Sequential([
    vectorize_layer,
    model,
    layers.Activation('sigmoid')
])

# Now accepts raw strings directly
export_model.predict(["This movie was great!", "Terrible film!"])

# ============================================================================
# MODULE 3: SIMPLE AUDIO RECOGNITION
# ============================================================================
"""
LEARNING OBJECTIVES:
- Load audio files with tf.keras.utils.audio_dataset_from_directory
- Convert waveforms to spectrograms using STFT
- Build CNN for audio classification
- Export model with preprocessing
"""

# 3.1 LOAD AUDIO DATASET
# ---------------------
# Dataset: Mini Speech Commands (8 commands: no, yes, down, go, left, up, right, stop)

# Load from directory structure
train_ds, val_ds = tf.keras.utils.audio_dataset_from_directory(
    directory='data/mini_speech_commands',
    batch_size=64,
    validation_split=0.2,
    seed=0,
    output_sequence_length=16000,  # Pad/truncate to 1 second at 16kHz
    subset='both'
)

# Squeeze the channel dimension (mono audio)
def squeeze(audio, labels):
    audio = tf.squeeze(audio, axis=-1)
    return audio, labels

train_ds = train_ds.map(squeeze, tf.data.AUTOTUNE)
val_ds = val_ds.map(squeeze, tf.data.AUTOTUNE)

# Split validation into val/test
test_ds = val_ds.shard(num_shards=2, index=0)
val_ds = val_ds.shard(num_shards=2, index=1)

# 3.2 CONVERT WAVEFORMS TO SPECTROGRAMS
# ------------------------------------
def get_spectrogram(waveform):
    # Short-time Fourier Transform
    spectrogram = tf.signal.stft(waveform, frame_length=255, frame_step=128)
    spectrogram = tf.abs(spectrogram)
    spectrogram = spectrogram[..., tf.newaxis]  # Add channel dimension
    return spectrogram

# Apply to datasets
def make_spec_ds(ds):
    return ds.map(lambda audio, label: (get_spectrogram(audio), label),
                  num_parallel_calls=tf.data.AUTOTUNE)

train_spectrogram_ds = make_spec_ds(train_ds)
val_spectrogram_ds = make_spec_ds(val_ds)
test_spectrogram_ds = make_spec_ds(test_ds)

# 3.3 BUILD CNN FOR SPECTROGRAM CLASSIFICATION
# ------------------------------------------
input_shape = (124, 129, 1)  # Spectrogram dimensions
num_labels = 8

# Build model with normalization
norm_layer = layers.Normalization()
norm_layer.adapt(train_spectrogram_ds.map(lambda spec, label: spec))

model = tf.keras.Sequential([
    layers.Input(shape=input_shape),
    layers.Resizing(32, 32),  # Downsample for faster training
    norm_layer,
    layers.Conv2D(32, 3, activation='relu'),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(num_labels),
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Configure for performance
train_spectrogram_ds = train_spectrogram_ds.cache().shuffle(10000).prefetch(tf.data.AUTOTUNE)
val_spectrogram_ds = val_spectrogram_ds.cache().prefetch(tf.data.AUTOTUNE)

history = model.fit(train_spectrogram_ds, validation_data=val_spectrogram_ds, epochs=10)

# 3.4 EXPORT END-TO-END MODEL
# --------------------------
class ExportModel(tf.Module):
    def __init__(self, model):
        self.model = model
        self.__call__.get_concrete_function(x=tf.TensorSpec(shape=(), dtype=tf.string))
    
    @tf.function
    def __call__(self, x):
        if x.dtype == tf.string:
            x = tf.io.read_file(x)
            x, _ = tf.audio.decode_wav(x, desired_channels=1, desired_samples=16000)
            x = tf.squeeze(x, axis=-1)
            x = x[tf.newaxis, :]
        x = get_spectrogram(x)
        return self.model(x, training=False)

export = ExportModel(model)
tf.saved_model.save(export, "saved_audio_model")

# ============================================================================
# MODULE 4: TRANSFER LEARNING FOR AUDIO WITH YAMNET
# ============================================================================
"""
LEARNING OBJECTIVES:
- Use YAMNet pre-trained model for audio feature extraction
- Extract embeddings for transfer learning
- Build custom classifier on YAMNet embeddings
- Handle environmental sound classification
"""

import tensorflow_hub as hub
import tensorflow_io as tfio

# 4.1 LOAD YAMNET PRE-TRAINED MODEL
# ---------------------------------
yamnet_model_handle = 'https://tfhub.dev/google/yamnet/1'
yamnet_model = hub.load(yamnet_model_handle)

# Load class names (521 audio event classes)
class_map_path = yamnet_model.class_map_path().numpy().decode('utf-8')
class_names = list(pd.read_csv(class_map_path)['display_name'])

# 4.2 LOAD AUDIO AND EXTRACT EMBEDDINGS
# ------------------------------------
def load_wav_16k_mono(filename):
    file_contents = tf.io.read_file(filename)
    wav, sample_rate = tf.audio.decode_wav(file_contents, desired_channels=1)
    wav = tf.squeeze(wav, axis=-1)
    wav = tfio.audio.resample(wav, rate_in=sample_rate, rate_out=16000)
    return wav

# Extract embeddings (1024-dim vectors for each 0.48s frame)
scores, embeddings, spectrogram = yamnet_model(testing_wav_data)
print(f"Embeddings shape: {embeddings.shape}")  # (num_frames, 1024)

# 4.3 BUILD CUSTOM CLASSIFIER ON EMBEDDINGS
# ----------------------------------------
# Dataset: ESC-50 (environmental sounds)
my_classes = ['dog', 'cat']
map_class_to_id = {'dog': 0, 'cat': 1}

# Filter dataset for selected classes
filtered_pd = pd_data[pd_data.category.isin(my_classes)]
filtered_pd = filtered_pd.assign(target=filtered_pd['category'].apply(lambda name: map_class_to_id[name]))

# Extract YAMNet embeddings for each audio file
def extract_embedding(wav_data, label, fold):
    scores, embeddings, spectrogram = yamnet_model(wav_data)
    num_embeddings = tf.shape(embeddings)[0]
    return (embeddings, tf.repeat(label, num_embeddings), tf.repeat(fold, num_embeddings))

# Simple classifier on top of embeddings
my_model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1024), dtype=tf.float32),
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(len(my_classes))
])

my_model.compile(loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                 optimizer='adam', metrics=['accuracy'])

# Train on embeddings
history = my_model.fit(train_ds, epochs=20, validation_data=val_ds)

# 4.4 EXPORT COMBINED MODEL
# ------------------------
# Combine YAMNet + custom classifier into one model
input_segment = tf.keras.layers.Input(shape=(), dtype=tf.float32, name='audio')
embedding_extraction_layer = hub.KerasLayer(yamnet_model_handle, trainable=False)
_, embeddings_output, _ = embedding_extraction_layer(input_segment)
serving_outputs = my_model(embeddings_output)
serving_outputs = tf.math.reduce_mean(serving_outputs, axis=0)  # Average over frames
serving_model = tf.keras.Model(input_segment, serving_outputs)

serving_model.save('audio_classifier', include_optimizer=False)

# ============================================================================
# MODULE 5: STRUCTURED DATA CLASSIFICATION
# ============================================================================
"""
LEARNING OBJECTIVES:
- Load CSV data with pandas
- Use Keras preprocessing layers (Normalization, CategoryEncoding, StringLookup)
- Build input pipeline with tf.data
- Handle mixed numeric and categorical features
"""

import pandas as pd

# 5.1 LOAD AND EXPLORE DATA
# ------------------------
# Dataset: PetFinder.my adoption prediction
dataset_url = 'http://storage.googleapis.com/download.tensorflow.org/data/petfinder-mini.zip'
csv_file = tf.keras.utils.get_file('petfinder_mini.zip', dataset_url, extract=True)
dataframe = pd.read_csv('datasets/petfinder-mini/petfinder-mini.csv')

# Create binary target (adopted or not)
dataframe['target'] = np.where(dataframe['AdoptionSpeed'] == 4, 0, 1)
dataframe = dataframe.drop(columns=['AdoptionSpeed', 'Description'])

# Split into train/val/test (80/10/10)
train, val, test = np.split(dataframe.sample(frac=1), [int(0.8*len(dataframe)), int(0.9*len(dataframe))])

# 5.2 CREATE TF.DATA DATASET
# -------------------------
def df_to_dataset(dataframe, shuffle=True, batch_size=32):
    df = dataframe.copy()
    labels = df.pop('target')
    df = {key: value.to_numpy()[:, tf.newaxis] for key, value in df.items()}
    ds = tf.data.Dataset.from_tensor_slices((dict(df), labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(dataframe))
    ds = ds.batch(batch_size).prefetch(batch_size)
    return ds

batch_size = 256
train_ds = df_to_dataset(train, batch_size=batch_size)
val_ds = df_to_dataset(val, shuffle=False, batch_size=batch_size)
test_ds = df_to_dataset(test, shuffle=False, batch_size=batch_size)

# 5.3 PREPROCESSING LAYERS
# -----------------------
# Numeric features: Normalization
def get_normalization_layer(name, dataset):
    normalizer = layers.Normalization(axis=None)
    feature_ds = dataset.map(lambda x, y: x[name])
    normalizer.adapt(feature_ds)
    return normalizer

# Categorical features: StringLookup + CategoryEncoding
def get_category_encoding_layer(name, dataset, dtype, max_tokens=None):
    if dtype == 'string':
        index = layers.StringLookup(max_tokens=max_tokens)
    else:
        index = layers.IntegerLookup(max_tokens=max_tokens)
    
    feature_ds = dataset.map(lambda x, y: x[name])
    index.adapt(feature_ds)
    encoder = layers.CategoryEncoding(num_tokens=index.vocabulary_size())
    return lambda feature: encoder(index(feature))

# 5.4 BUILD MODEL
# --------------
all_inputs = {}
encoded_features = []

# Numeric features
for header in ['PhotoAmt', 'Fee']:
    numeric_col = tf.keras.Input(shape=(1,), name=header)
    normalization_layer = get_normalization_layer(header, train_ds)
    encoded_numeric_col = normalization_layer(numeric_col)
    all_inputs[header] = numeric_col
    encoded_features.append(encoded_numeric_col)

# Categorical features
categorical_cols = ['Type', 'Color1', 'Color2', 'Gender', 'MaturitySize',
                    'FurLength', 'Vaccinated', 'Sterilized', 'Health', 'Breed1']

for header in categorical_cols:
    categorical_col = tf.keras.Input(shape=(1,), name=header, dtype='string')
    encoding_layer = get_category_encoding_layer(header, train_ds, 'string', max_tokens=5)
    encoded_categorical_col = encoding_layer(categorical_col)
    all_inputs[header] = categorical_col
    encoded_features.append(encoded_categorical_col)

# Age (integer categorical)
age_col = tf.keras.Input(shape=(1,), name='Age', dtype='int64')
encoding_layer = get_category_encoding_layer('Age', train_ds, 'int64', max_tokens=5)
encoded_age_col = encoding_layer(age_col)
all_inputs['Age'] = age_col
encoded_features.append(encoded_age_col)

# Combine features and train
all_features = tf.keras.layers.concatenate(encoded_features)
x = tf.keras.layers.Dense(32, activation="relu")(all_features)
x = tf.keras.layers.Dropout(0.5)(x)
output = tf.keras.layers.Dense(1)(x)

model = tf.keras.Model(all_inputs, output)
model.compile(optimizer='adam',
              loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
              metrics=["accuracy"])

model.fit(train_ds, epochs=10, validation_data=val_ds)

# ============================================================================
# MODULE 6: TIME SERIES FORECASTING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Handle time series data with windowing
- Build baseline, linear, dense, CNN, and LSTM models
- Make single-step and multi-step predictions
- Implement autoregressive forecasting
"""

import pandas as pd
import numpy as np

# 6.1 LOAD AND PREPROCESS WEATHER DATA
# -----------------------------------
# Dataset: Jena climate data (14 features, 10-min intervals)
df = pd.read_csv(csv_path)
df = df[5::6]  # Resample to hourly

# Feature engineering - convert wind direction to vectors
wv = df.pop('wv (m/s)')
max_wv = df.pop('max. wv (m/s)')
wd_rad = df.pop('wd (deg)') * np.pi / 180
df['Wx'] = wv * np.cos(wd_rad)
df['Wy'] = wv * np.sin(wd_rad)
df['max Wx'] = max_wv * np.cos(wd_rad)
df['max Wy'] = max_wv * np.sin(wd_rad)

# Time features (sin/cos encoding)
timestamp_s = date_time.map(pd.Timestamp.timestamp)
day = 24 * 60 * 60
year = 365.2425 * day
df['Day sin'] = np.sin(timestamp_s * (2 * np.pi / day))
df['Day cos'] = np.cos(timestamp_s * (2 * np.pi / day))
df['Year sin'] = np.sin(timestamp_s * (2 * np.pi / year))
df['Year cos'] = np.cos(timestamp_s * (2 * np.pi / year))

# Normalize
train_df = df[0:int(n*0.7)]
val_df = df[int(n*0.7):int(n*0.9)]
test_df = df[int(n*0.9):]
train_mean = train_df.mean()
train_std = train_df.std()
train_df = (train_df - train_mean) / train_std
val_df = (val_df - train_mean) / train_std
test_df = (test_df - train_mean) / train_std

# 6.2 DATA WINDOWING
# -----------------
class WindowGenerator:
    def __init__(self, input_width, label_width, shift,
                 train_df=train_df, val_df=val_df, test_df=test_df,
                 label_columns=None):
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.label_columns = label_columns
        self.input_width = input_width
        self.label_width = label_width
        self.shift = shift
        self.total_window_size = input_width + shift
        
    def make_dataset(self, data):
        data = np.array(data, dtype=np.float32)
        ds = tf.keras.utils.timeseries_dataset_from_array(
            data=data, targets=None,
            sequence_length=self.total_window_size,
            sequence_stride=1, shuffle=True, batch_size=32)
        ds = ds.map(self.split_window)
        return ds
    
    def split_window(self, features):
        inputs = features[:, :self.input_width, :]
        labels = features[:, -self.label_width:, :]
        if self.label_columns:
            labels = tf.stack([labels[:, :, self.column_indices[name]] 
                              for name in self.label_columns], axis=-1)
        return inputs, labels

# Single-step window (predict 1 hour ahead from current conditions)
single_step_window = WindowGenerator(input_width=1, label_width=1, shift=1,
                                     label_columns=['T (degC)'])

# Multi-step window (predict 24 hours ahead from 24 hours of history)
multi_window = WindowGenerator(input_width=24, label_width=24, shift=24)

# 6.3 SINGLE-STEP MODELS
# ---------------------
# Baseline: predict current temperature
class Baseline(tf.keras.Model):
    def call(self, inputs):
        return inputs

# Linear model
linear = tf.keras.Sequential([tf.keras.layers.Dense(units=1)])

# Dense model
dense = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(1)
])

# CNN model (uses 3 hours of history)
conv_model = tf.keras.Sequential([
    tf.keras.layers.Conv1D(filters=32, kernel_size=3, activation='relu'),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])

# LSTM model
lstm_model = tf.keras.Sequential([
    tf.keras.layers.LSTM(32, return_sequences=True),
    tf.keras.layers.Dense(1)
])

# 6.4 MULTI-STEP MODELS
# --------------------
# Single-shot: predict all 24 steps at once
multi_dense_model = tf.keras.Sequential([
    tf.keras.layers.Lambda(lambda x: x[:, -1:, :]),  # Last time step only
    tf.keras.layers.Dense(512, activation='relu'),
    tf.keras.layers.Dense(24 * num_features),  # Output all steps
    tf.keras.layers.Reshape([24, num_features])
])

# Autoregressive: predict one step, feed back as input
class FeedBack(tf.keras.Model):
    def __init__(self, units, out_steps):
        super().__init__()
        self.out_steps = out_steps
        self.lstm_cell = tf.keras.layers.LSTMCell(units)
        self.lstm_rnn = tf.keras.layers.RNN(self.lstm_cell, return_state=True)
        self.dense = tf.keras.layers.Dense(num_features)
    
    def call(self, inputs):
        # Initialize with warmup
        x, *state = self.lstm_rnn(inputs)
        prediction = self.dense(x)
        predictions = [prediction]
        
        # Autoregressive loop
        for _ in range(1, self.out_steps):
            x, state = self.lstm_cell(prediction, states=state)
            prediction = self.dense(x)
            predictions.append(prediction)
        
        return tf.stack(predictions, axis=1)

# 6.5 TRAINING UTILITY
# -------------------
def compile_and_fit(model, window, patience=2):
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                                      patience=patience, mode='min')
    model.compile(loss=tf.keras.losses.MeanSquaredError(),
                  optimizer=tf.keras.optimizers.Adam(),
                  metrics=[tf.keras.metrics.MeanAbsoluteError()])
    return model.fit(window.train, epochs=20, validation_data=window.val,
                     callbacks=[early_stopping])

# Train models
history = compile_and_fit(lstm_model, single_step_window)

# ============================================================================
# APPENDIX: BEST PRACTICES & QUICK REFERENCE
# ============================================================================

"""
IMAGE SEGMENTATION:
- Use pre-trained encoders (MobileNetV2, ResNet) for feature extraction
- Skip connections preserve spatial information
- Handle class imbalance with sample weights or weighted loss
- Data augmentation must apply same transforms to images and masks

TEXT CLASSIFICATION:
- TextVectorization handles standardization, tokenization, vectorization
- Embedding layers learn word representations
- GlobalAveragePooling1D reduces sequence dimension
- Include preprocessing in exported models for production

AUDIO CLASSIFICATION:
- Convert waveforms to spectrograms (2D images of frequency over time)
- Use STFT (Short-Time Fourier Transform) for time-frequency representation
- YAMNet provides pre-trained embeddings for transfer learning
- Frame-level predictions can be aggregated for clip-level results

STRUCTURED DATA:
- Use Keras preprocessing layers for normalization and encoding
- StringLookup/IntegerLookup for categorical features
- CategoryEncoding for one-hot/multi-hot encoding
- Combine features with concatenate layer

TIME SERIES:
- WindowGenerator class handles input/label slicing
- Baseline models provide performance reference
- CNNs capture local patterns, RNNs capture long-term dependencies
- Autoregressive models can generate variable-length sequences
"""

print("=" * 80)
print("TENSORFLOW ADVANCED VISION & AUDIO LEARNING GUIDE COMPLETE")
print("=" * 80)
print("\n✅ 6 comprehensive modules covered:")
print("  1. Image Segmentation with U-Net")
print("  2. Text Classification with Keras")
print("  3. Simple Audio Recognition")
print("  4. Transfer Learning for Audio with YAMNet")
print("  5. Structured Data Classification")
print("  6. Time Series Forecasting")
```
```python
"""
================================================================================
TENSORFLOW GENERATIVE & REINFORCEMENT LEARNING GUIDE
================================================================================
Based on official TensorFlow documentation
Organized as 6 progressive modules for systematic learning
Total: ~1200 lines of condensed, actionable content
================================================================================
"""

# ============================================================================
# MODULE 1: NEURAL STYLE TRANSFER
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand content vs style representations in CNNs
- Extract features from pre-trained VGG19
- Implement Gram matrix for style representation
- Optimize images to match content and style targets
"""

import tensorflow as tf
import numpy as np
import PIL.Image

# 1.1 LOAD AND PREPROCESS IMAGES
# ------------------------------
def load_img(path_to_img, max_dim=512):
    img = tf.io.read_file(path_to_img)
    img = tf.image.decode_image(img, channels=3)
    img = tf.image.convert_image_dtype(img, tf.float32)
    
    shape = tf.cast(tf.shape(img)[:-1], tf.float32)
    long_dim = max(shape)
    scale = max_dim / long_dim
    new_shape = tf.cast(shape * scale, tf.int32)
    img = tf.image.resize(img, new_shape)
    img = img[tf.newaxis, :]
    return img

def tensor_to_image(tensor):
    tensor = tensor * 255
    tensor = np.array(tensor, dtype=np.uint8)
    if np.ndim(tensor) > 3:
        tensor = tensor[0]
    return PIL.Image.fromarray(tensor)

# 1.2 BUILD VGG19 FEATURE EXTRACTOR
# --------------------------------
# Content layer captures object structure
content_layers = ['block5_conv2']
# Style layers capture textures and patterns
style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 
                'block4_conv1', 'block5_conv1']

def vgg_layers(layer_names):
    vgg = tf.keras.applications.VGG19(include_top=False, weights='imagenet')
    vgg.trainable = False
    outputs = [vgg.get_layer(name).output for name in layer_names]
    return tf.keras.Model([vgg.input], outputs)

# 1.3 GRAM MATRIX FOR STYLE REPRESENTATION
# ---------------------------------------
def gram_matrix(input_tensor):
    """Computes correlations between feature maps (style representation)"""
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / (num_locations)

# 1.4 STYLE CONTENT MODEL
# ----------------------
class StyleContentModel(tf.keras.models.Model):
    def __init__(self, style_layers, content_layers):
        super().__init__()
        self.vgg = vgg_layers(style_layers + content_layers)
        self.style_layers = style_layers
        self.content_layers = content_layers
        self.num_style_layers = len(style_layers)
        self.vgg.trainable = False
    
    def call(self, inputs):
        inputs = inputs * 255.0
        preprocessed = tf.keras.applications.vgg19.preprocess_input(inputs)
        outputs = self.vgg(preprocessed)
        style_outputs, content_outputs = (outputs[:self.num_style_layers],
                                          outputs[self.num_style_layers:])
        
        style_outputs = [gram_matrix(style) for style in style_outputs]
        content_dict = {name: value for name, value in zip(self.content_layers, content_outputs)}
        style_dict = {name: value for name, value in zip(self.style_layers, style_outputs)}
        return {'content': content_dict, 'style': style_dict}

# 1.5 OPTIMIZATION LOOP
# --------------------
def style_content_loss(outputs, style_targets, content_targets, 
                       style_weight=1e-2, content_weight=1e4):
    style_loss = tf.add_n([tf.reduce_mean((outputs['style'][name] - style_targets[name])**2) 
                           for name in outputs['style'].keys()])
    style_loss *= style_weight / len(outputs['style'])
    
    content_loss = tf.add_n([tf.reduce_mean((outputs['content'][name] - content_targets[name])**2) 
                             for name in outputs['content'].keys()])
    content_loss *= content_weight / len(outputs['content'])
    
    return style_loss + content_loss

# Training loop
extractor = StyleContentModel(style_layers, content_layers)
style_targets = extractor(style_image)['style']
content_targets = extractor(content_image)['content']

image = tf.Variable(content_image)
opt = tf.keras.optimizers.Adam(learning_rate=0.02, beta_1=0.99, epsilon=1e-1)

@tf.function
def train_step(image):
    with tf.GradientTape() as tape:
        outputs = extractor(image)
        loss = style_content_loss(outputs, style_targets, content_targets)
        loss += 30 * tf.image.total_variation(image)  # Total variation regularization
    
    grad = tape.gradient(loss, image)
    opt.apply_gradients([(grad, image)])
    image.assign(tf.clip_by_value(image, 0.0, 1.0))

# ============================================================================
# MODULE 2: DEEP DREAM
# ============================================================================
"""
LEARNING OBJECTIVES:
- Maximize activations of chosen layers
- Implement gradient ascent on images
- Use octave scaling for multi-resolution effects
- Handle large images with tiling
"""

# 2.1 FEATURE EXTRACTION MODEL
# ---------------------------
base_model = tf.keras.applications.InceptionV3(include_top=False, weights='imagenet')
# Choose layers that produce interesting patterns
layer_names = ['mixed3', 'mixed5']
layers = [base_model.get_layer(name).output for name in layer_names]
dream_model = tf.keras.Model(inputs=base_model.input, outputs=layers)

# 2.2 LOSS FUNCTION (Maximize activations)
# ---------------------------------------
def calc_loss(img, model):
    img_batch = tf.expand_dims(img, axis=0)
    layer_activations = model(img_batch)
    losses = [tf.math.reduce_mean(act) for act in layer_activations]
    return tf.reduce_sum(losses)

# 2.3 GRADIENT ASCENT STEP
# -----------------------
@tf.function
def deepdream_step(img, model, step_size=0.01):
    with tf.GradientTape() as tape:
        tape.watch(img)
        loss = calc_loss(img, model)
    
    gradients = tape.gradient(loss, img)
    gradients /= tf.math.reduce_std(gradients) + 1e-8
    img = img + gradients * step_size
    return tf.clip_by_value(img, -1, 1), loss

# 2.4 OCTAVE SCALING (Multi-resolution)
# ------------------------------------
def run_deep_dream_simple(img, steps=100, step_size=0.01):
    img = tf.keras.applications.inception_v3.preprocess_input(img)
    for step in range(steps):
        img, loss = deepdream_step(img, dream_model, step_size)
        if step % 20 == 0:
            print(f"Step {step}, loss: {loss}")
    return deprocess(img)

# Octave scaling for better results
OCTAVE_SCALE = 1.30
for n in range(-2, 3):
    new_shape = tf.cast(float_base_shape * (OCTAVE_SCALE ** n), tf.int32)
    img = tf.image.resize(img, new_shape)
    img = run_deep_dream_simple(img, steps=50, step_size=0.01)

# ============================================================================
# MODULE 3: DCGAN (DEEP CONVOLUTIONAL GAN)
# ============================================================================
"""
LEARNING OBJECTIVES:
- Build generator with Conv2DTranspose layers
- Build discriminator with Conv2D layers
- Implement adversarial training loop
- Generate MNIST digits from random noise
"""

# 3.1 GENERATOR (Creates fake images)
# ----------------------------------
def make_generator_model():
    model = tf.keras.Sequential([
        # Start with dense layer and reshape
        tf.keras.layers.Dense(7*7*256, use_bias=False, input_shape=(100,)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.LeakyReLU(),
        tf.keras.layers.Reshape((7, 7, 256)),
        
        # Upsample to 14x14
        tf.keras.layers.Conv2DTranspose(128, (5,5), strides=(1,1), padding='same', use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.LeakyReLU(),
        
        # Upsample to 28x28
        tf.keras.layers.Conv2DTranspose(64, (5,5), strides=(2,2), padding='same', use_bias=False),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.LeakyReLU(),
        
        # Output layer (28x28x1, tanh activation)
        tf.keras.layers.Conv2DTranspose(1, (5,5), strides=(2,2), padding='same', use_bias=False, activation='tanh')
    ])
    return model

# 3.2 DISCRIMINATOR (Distinguishes real from fake)
# -----------------------------------------------
def make_discriminator_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (5,5), strides=(2,2), padding='same', input_shape=(28,28,1)),
        tf.keras.layers.LeakyReLU(),
        tf.keras.layers.Dropout(0.3),
        
        tf.keras.layers.Conv2D(128, (5,5), strides=(2,2), padding='same'),
        tf.keras.layers.LeakyReLU(),
        tf.keras.layers.Dropout(0.3),
        
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1)
    ])
    return model

# 3.3 LOSS FUNCTIONS
# -----------------
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

# 3.4 TRAINING LOOP
# ----------------
generator = make_generator_model()
discriminator = make_discriminator_model()
gen_optimizer = tf.keras.optimizers.Adam(1e-4)
disc_optimizer = tf.keras.optimizers.Adam(1e-4)

@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, 100])
    
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)
        
        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)
        
        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)
    
    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    
    gen_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    disc_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

# ============================================================================
# MODULE 4: PIX2PIX (IMAGE-TO-IMAGE TRANSLATION)
# ============================================================================
"""
LEARNING OBJECTIVES:
- Build U-Net generator with skip connections
- Build PatchGAN discriminator
- Implement conditional GAN training
- Combine adversarial and L1 loss
"""

# 4.1 U-NET GENERATOR (Encoder-Decoder with Skip Connections)
# ----------------------------------------------------------
def downsample(filters, size, apply_batchnorm=True):
    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Conv2D(filters, size, strides=2, padding='same', use_bias=False))
    if apply_batchnorm:
        result.add(tf.keras.layers.BatchNormalization())
    result.add(tf.keras.layers.LeakyReLU())
    return result

def upsample(filters, size, apply_dropout=False):
    result = tf.keras.Sequential()
    result.add(tf.keras.layers.Conv2DTranspose(filters, size, strides=2, padding='same', use_bias=False))
    result.add(tf.keras.layers.BatchNormalization())
    if apply_dropout:
        result.add(tf.keras.layers.Dropout(0.5))
    result.add(tf.keras.layers.ReLU())
    return result

def Generator():
    inputs = tf.keras.layers.Input(shape=[256, 256, 3])
    
    down_stack = [
        downsample(64, 4, apply_batchnorm=False),  # 128x128
        downsample(128, 4),  # 64x64
        downsample(256, 4),  # 32x32
        downsample(512, 4),  # 16x16
        downsample(512, 4),  # 8x8
        downsample(512, 4),  # 4x4
        downsample(512, 4),  # 2x2
        downsample(512, 4),  # 1x1
    ]
    
    up_stack = [
        upsample(512, 4, apply_dropout=True),  # 2x2
        upsample(512, 4, apply_dropout=True),  # 4x4
        upsample(512, 4, apply_dropout=True),  # 8x8
        upsample(512, 4),  # 16x16
        upsample(256, 4),  # 32x32
        upsample(128, 4),  # 64x64
        upsample(64, 4),   # 128x128
    ]
    
    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)
    
    skips = reversed(skips[:-1])
    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = tf.keras.layers.Concatenate()([x, skip])
    
    last = tf.keras.layers.Conv2DTranspose(3, 4, strides=2, padding='same', activation='tanh')
    return tf.keras.Model(inputs=inputs, outputs=last(x))

# 4.2 PATCHGAN DISCRIMINATOR
# -------------------------
def Discriminator():
    inp = tf.keras.layers.Input(shape=[256, 256, 3], name='input_image')
    tar = tf.keras.layers.Input(shape=[256, 256, 3], name='target_image')
    x = tf.keras.layers.concatenate([inp, tar])
    
    x = downsample(64, 4, False)(x)
    x = downsample(128, 4)(x)
    x = downsample(256, 4)(x)
    
    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(512, 4, strides=1, use_bias=False)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.LeakyReLU()(x)
    x = tf.keras.layers.ZeroPadding2D()(x)
    x = tf.keras.layers.Conv2D(1, 4, strides=1)(x)
    
    return tf.keras.Model(inputs=[inp, tar], outputs=x)

# 4.3 LOSS FUNCTIONS
# -----------------
LAMBDA = 100

def generator_loss(disc_generated_output, gen_output, target):
    gan_loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)(
        tf.ones_like(disc_generated_output), disc_generated_output)
    l1_loss = tf.reduce_mean(tf.abs(target - gen_output))
    return gan_loss + (LAMBDA * l1_loss)

def discriminator_loss(disc_real_output, disc_generated_output):
    real_loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)(
        tf.ones_like(disc_real_output), disc_real_output)
    fake_loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)(
        tf.zeros_like(disc_generated_output), disc_generated_output)
    return real_loss + fake_loss

# ============================================================================
# MODULE 5: VARIATIONAL AUTOENCODER (VAE)
# ============================================================================
"""
LEARNING OBJECTIVES:
- Understand latent variable modeling
- Implement reparameterization trick
- Build encoder and decoder networks
- Maximize ELBO (Evidence Lower Bound)
"""

# 5.1 VAE MODEL
# ------------
class CVAE(tf.keras.Model):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        
        # Encoder: images -> latent distribution parameters
        self.encoder = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, 3, strides=2, activation='relu'),
            tf.keras.layers.Conv2D(64, 3, strides=2, activation='relu'),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(latent_dim + latent_dim)  # mean + logvar
        ])
        
        # Decoder: latent samples -> reconstructed images
        self.decoder = tf.keras.Sequential([
            tf.keras.layers.InputLayer(input_shape=(latent_dim,)),
            tf.keras.layers.Dense(7*7*32, activation='relu'),
            tf.keras.layers.Reshape((7, 7, 32)),
            tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu'),
            tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu'),
            tf.keras.layers.Conv2DTranspose(1, 3, strides=1, padding='same')
        ])
    
    def encode(self, x):
        mean, logvar = tf.split(self.encoder(x), num_or_size_splits=2, axis=1)
        return mean, logvar
    
    def reparameterize(self, mean, logvar):
        eps = tf.random.normal(shape=mean.shape)
        return eps * tf.exp(logvar * 0.5) + mean
    
    def decode(self, z, apply_sigmoid=False):
        logits = self.decoder(z)
        if apply_sigmoid:
            return tf.sigmoid(logits)
        return logits

# 5.2 LOSS FUNCTION (ELBO)
# -----------------------
def log_normal_pdf(sample, mean, logvar):
    log2pi = tf.math.log(2. * np.pi)
    return tf.reduce_sum(-0.5 * ((sample - mean)**2. * tf.exp(-logvar) + logvar + log2pi), axis=1)

def compute_loss(model, x):
    mean, logvar = model.encode(x)
    z = model.reparameterize(mean, logvar)
    x_logit = model.decode(z)
    
    cross_ent = tf.nn.sigmoid_cross_entropy_with_logits(logits=x_logit, labels=x)
    logpx_z = -tf.reduce_sum(cross_ent, axis=[1, 2, 3])
    logpz = log_normal_pdf(z, 0., 0.)
    logqz_x = log_normal_pdf(z, mean, logvar)
    return -tf.reduce_mean(logpx_z + logpz - logqz_x)

# ============================================================================
# MODULE 6: ACTOR-CRITIC REINFORCEMENT LEARNING
# ============================================================================
"""
LEARNING OBJECTIVES:
- Implement policy gradient methods
- Build shared actor-critic network
- Compute advantages and returns
- Train on CartPole environment
"""

import gym
import collections
import statistics

# 6.1 ACTOR-CRITIC NETWORK
# -----------------------
class ActorCritic(tf.keras.Model):
    def __init__(self, num_actions, num_hidden_units=128):
        super().__init__()
        self.common = tf.keras.layers.Dense(num_hidden_units, activation='relu')
        self.actor = tf.keras.layers.Dense(num_actions)      # Policy
        self.critic = tf.keras.layers.Dense(1)               # Value function
    
    def call(self, inputs):
        x = self.common(inputs)
        return self.actor(x), self.critic(x)

# 6.2 COMPUTE EXPECTED RETURNS (Discounted rewards)
# ------------------------------------------------
def get_expected_return(rewards, gamma=0.99, standardize=True):
    n = tf.shape(rewards)[0]
    returns = tf.TensorArray(dtype=tf.float32, size=n)
    rewards = tf.cast(rewards[::-1], dtype=tf.float32)
    discounted_sum = tf.constant(0.0)
    
    for i in tf.range(n):
        reward = rewards[i]
        discounted_sum = reward + gamma * discounted_sum
        returns = returns.write(i, discounted_sum)
    
    returns = returns.stack()[::-1]
    
    if standardize:
        returns = (returns - tf.math.reduce_mean(returns)) / (tf.math.reduce_std(returns) + 1e-8)
    return returns

# 6.3 LOSS FUNCTIONS
# -----------------
huber_loss = tf.keras.losses.Huber(reduction=tf.keras.losses.Reduction.SUM)

def compute_loss(action_probs, values, returns):
    advantage = returns - values
    action_log_probs = tf.math.log(action_probs)
    actor_loss = -tf.math.reduce_sum(action_log_probs * advantage)
    critic_loss = huber_loss(values, returns)
    return actor_loss + critic_loss

# 6.4 TRAINING LOOP
# ----------------
@tf.function
def train_step(initial_state, model, optimizer, gamma=0.99, max_steps=500):
    with tf.GradientTape() as tape:
        action_probs, values, rewards = run_episode(initial_state, model, max_steps)
        returns = get_expected_return(rewards, gamma)
        
        action_probs, values, returns = [tf.expand_dims(x, 1) for x in [action_probs, values, returns]]
        loss = compute_loss(action_probs, values, returns)
    
    grads = tape.gradient(loss, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return tf.math.reduce_sum(rewards)

# Training loop for CartPole
env = gym.make("CartPole-v1")
model = ActorCritic(num_actions=2)
optimizer = tf.keras.optimizers.Adam(learning_rate=0.01)

episodes_reward = collections.deque(maxlen=100)
for episode in range(10000):
    state, _ = env.reset()
    state = tf.constant(state, dtype=tf.float32)
    episode_reward = train_step(state, model, optimizer)
    episodes_reward.append(episode_reward)
    running_reward = statistics.mean(episodes_reward)
    
    if running_reward > 475 and episode >= 100:
        print(f"Solved at episode {episode}!")
        break

# ============================================================================
# APPENDIX: QUICK REFERENCE
# ============================================================================

"""
GENERATIVE MODELS COMPARISON:
----------------------------
- Style Transfer: Optimizes pixel values to match content/style statistics
- DeepDream: Maximizes layer activations via gradient ascent
- GANs: Generator vs Discriminator adversarial training
- Pix2Pix: Conditional GAN for paired image translation
- CycleGAN: Unpaired image translation with cycle consistency
- VAE: Learns latent distribution, generates via sampling
- DCGAN: Deep convolutional GAN for image generation

LOSS FUNCTIONS REFERENCE:
------------------------
- Style Transfer: Content loss (MSE) + Style loss (Gram matrix) + TV loss
- GAN Generator: Binary cross-entropy (fool discriminator)
- GAN Discriminator: Binary cross-entropy (real vs fake)
- Pix2Pix: GAN loss + L1 loss (LAMBDA=100)
- CycleGAN: GAN loss + Cycle consistency loss + Identity loss
- VAE: Reconstruction loss + KL divergence (ELBO)

REINFORCEMENT LEARNING:
---------------------
- Actor: Learns policy π(a|s)
- Critic: Learns value function V(s)
- Advantage: A = G_t - V(s_t)
- Returns: Discounted cumulative rewards
- Policy Gradient: ∇J(θ) = E[∇log π(a|s) * A]

KEY HYPERPARAMETERS:
------------------
- Style Transfer: style_weight=1e-2, content_weight=1e4, TV_weight=30
- DCGAN: lr=1e-4, beta1=0.5, latent_dim=100
- Pix2Pix: lr=2e-4, beta1=0.5, LAMBDA=100
- CycleGAN: lr=2e-4, beta1=0.5, LAMBDA=10
- VAE: lr=1e-4, latent_dim=2-50
- Actor-Critic: lr=0.01, gamma=0.99
"""

print("=" * 80)
print("TENSORFLOW GENERATIVE & REINFORCEMENT LEARNING GUIDE COMPLETE")
print("=" * 80)
print("\n✅ 6 comprehensive modules covered:")
print("  1. Neural Style Transfer")
print("  2. DeepDream")
print("  3. DCGAN (Deep Convolutional GAN)")
print("  4. Pix2Pix (Image-to-Image Translation)")
print("  5. Variational Autoencoder (VAE)")
print("  6. Actor-Critic Reinforcement Learning")
```
