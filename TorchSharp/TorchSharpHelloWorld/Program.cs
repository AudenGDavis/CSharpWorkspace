using TorchSharp;
using static TorchSharp.torch;

// Confirm which backend actually loaded
Console.WriteLine($"TorchSharp is using device: {(torch.cuda.is_available() ? "CUDA" : "CPU")}");

// Create two small tensors (the core data structure — an n-dimensional array with
// GPU/CPU-agnostic math operations built in)
torch.Tensor a = torch.tensor(new float[] { 1, 2, 3, 4 });
torch.Tensor b = torch.tensor(new float[] { 10, 20, 30, 40 });

torch.Tensor c = a + b;

Console.WriteLine("a: " + a.ToString(TorchSharp.TensorStringStyle.Numpy));
Console.WriteLine("b: " + b.ToString(TorchSharp.TensorStringStyle.Numpy));
Console.WriteLine("a + b: " + c.ToString(TorchSharp.TensorStringStyle.Numpy));

// A tiny taste of the shape that matters for your project: a matrix-vector multiply,
// which is exactly what one layer of your neural net forward pass is doing.
var weights = torch.rand(4, 3); // 4 inputs -> 3 outputs, random weights
var input = torch.tensor(new float[] { 0.5f, 0.1f, -0.3f, 0.8f });

var output = torch.matmul(input, weights);
Console.WriteLine("Layer output: " + output.ToString(TorchSharp.TensorStringStyle.Numpy));