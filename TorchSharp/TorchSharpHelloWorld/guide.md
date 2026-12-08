# TorchSharp Quick Reference (Courtesy of Claude)

*Notes assume an Apple Silicon Mac (M1/M2/M3, ARM64) with no CUDA-capable hardware.*

---

## 1. What TorchSharp Actually Is

TorchSharp is a .NET binding to libtorch — the same C++ tensor/autograd engine that powers PyTorch, just called from C# instead of Python. You get tensors, GPU dispatch, autograd, and linear algebra ops without leaving the .NET ecosystem.

---

## 2. Installation

```
dotnet add package TorchSharp
dotnet add package TorchSharp-cpu
```

- `TorchSharp` — the managed API surface.
- `TorchSharp-cpu` — the native CPU backend binaries. On Apple Silicon this is the backend you always have available, regardless of GPU support.
- There is no CUDA package to install on Apple Silicon — CUDA is NVIDIA-only. Don't add `TorchSharp-cuda-*` packages; they won't run on this hardware.
- GPU acceleration on Apple Silicon comes through **MPS — Metal Performance Shaders (MPS)**, Apple's GPU compute API. There's no separate NuGet package for it, but MPS **op coverage** (which tensor operations are actually implemented for the MPS backend) is incomplete compared to CPU or CUDA. Some ops silently fall back or throw — always benchmark before committing a pipeline to MPS.

---

## 3. Device Selection

```csharp
using TorchSharp;
using static TorchSharp.torch;

// Check what's actually available at runtime — don't assume
bool mpsAvailable = torch.mps_is_available();

var device = mpsAvailable ? new torch.Device(DeviceType.MPS) : torch.CPU;

var tensor = torch.zeros(new long[] { 10, 10 }, device: device);
```

**Gotcha:** every tensor involved in an operation must be on the *same* device. Mixing a CPU tensor and an MPS tensor in one op throws a runtime error.

---

## 4. Creating Tensors

```csharp
float[] data = new float[] { 1f, 2f, 3f, 4f };
var t = torch.tensor(data, dtype: ScalarType.Float32).reshape(2, 2);

// Back out to a C# array — always sync to CPU first
float[] result = t.cpu().data<float>().ToArray();
```

**Always specify `dtype: ScalarType.Float32` explicitly.** TorchSharp will sometimes infer `double` (Float64) from a plain C# array, which is a silent 2x memory/bandwidth cost, and can also cause dtype-mismatch errors when combined with Float32 tensors elsewhere.

---

## 5. Core Tensor Ops

```csharp
var a = torch.rand(3, 3);
var b = torch.rand(3, 3);

var sum = a + b;
var elementwise = a * b;
var matmul = torch.matmul(a, b);
var sig = torch.sigmoid(a);
var relu = torch.relu(a);
```

For **batched** matrix multiplication (a stack of matrices multiplied against a stack of inputs, batch dimension first), use `torch.bmm` rather than looping matmuls one at a time:

```csharp
// a: [batch, n, m], b: [batch, m, p]
var batched = torch.bmm(a, b); // [batch, n, p]
```

---

## 6. No-Grad Mode

If you're only running forward passes (inference) and don't need gradients, wrap the work in `no_grad()` to skip computation-graph bookkeeping — this saves memory and time:

```csharp
using (torch.no_grad())
{
    var output = torch.sigmoid(torch.matmul(input, weights));
}
```

Tensors also default to `requires_grad: false` unless you explicitly ask for gradient tracking.

---

## 7. Basic Autograd (If You Do Need Gradients)

```csharp
var x = torch.tensor(new float[] { 2f }, requires_grad: true);
var y = x * x;
y.backward();
var grad = x.grad(); // dy/dx
```

Any tensor with `requires_grad: true` accumulates a computation graph; call `.backward()` on a scalar output to populate `.grad()` on its inputs. Call `x.grad().zero_()` (or use an optimizer's `zero_grad()`) between steps — gradients accumulate by default rather than resetting.

---

## 8. Memory & Disposal

libtorch tensors are backed by native (unmanaged) memory — the .NET garbage collector doesn't know how large they are and won't collect them promptly. TorchSharp tensors implement `IDisposable`:

```csharp
using var t = torch.tensor(data);
// disposed automatically at end of scope
```

In any loop that creates many intermediate tensors (training loops, batch processing), wrap short-lived tensors in `using` or explicitly call `.Dispose()` to avoid memory growth.

---

## 9. Saving / Loading Tensors

```csharp
// Save
tensor.save("weights.dat");

// Load
var loaded = torch.load("weights.dat");
```

This is TorchSharp's own binary tensor format — not a generic interchange format. If you need to move data outside the .NET/libtorch world, convert to/from a plain array or a portable format (e.g. JSON, CSV) at the boundary.

---

## 10. Quick Gotcha List

| Issue | Fix |
|---|---|
| Tensor on wrong device | Explicitly `.to(device)` before any op combining tensors |
| Silent Float64 promotion | Always pass `dtype: ScalarType.Float32` on creation |
| MPS op not implemented | Falls back or throws — catch early via benchmarking, not in production |
| Native memory not freed | Wrap in `using` or call `.Dispose()` on short-lived tensors |
| Gradients accumulating unexpectedly | Zero gradients between optimization steps |
| Looping single matmuls over a batch | Use `torch.bmm` for batched matrix multiplication |

---

## 11. CPU vs. MPS — General Guidance

For small tensors or small batch sizes, the fixed overhead of dispatching work to the GPU through MPS can outweigh the benefit, so CPU may actually be faster. There's no universal rule — benchmark both paths for your specific tensor sizes and operation mix before committing to one.