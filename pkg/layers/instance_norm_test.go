package layers

import (
	"fmt"
	"math"
	"testing"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

func TestInstanceNormForward4D(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(4, engine)

	inputData := tensor.Zeros(2, 4, 2, 2)
	for n := range 2 {
		for c := range 4 {
			for h := range 2 {
				for w := range 2 {
					idx := instanceIndex4D(2, 4, 2, 2, n, c, h, w)
					inputData.Data[idx] = float64(n*100+c*10+h*3+w) + 1
				}
			}
		}
	}
	input := graph.NewNode(inputData, nil, nil)

	output := in.Forward(input)

	if len(output.Value.Shape) != 4 {
		t.Fatalf("output shape = %v, want 4D", output.Value.Shape)
	}

	for n := range 2 {
		for c := range 4 {
			mean, variance := instanceMeanVar4D(output.Value.Data, 2, 4, 2, 2, n, c)
			if math.Abs(mean) > 1e-5 {
				t.Errorf("sample %d channel %d: mean = %v, want ~0", n, c, mean)
			}
			if math.Abs(variance-1.0) > 1e-4 {
				t.Errorf("sample %d channel %d: variance = %v, want ~1", n, c, variance)
			}
		}
	}
}

func TestInstanceNormForward2D(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(2, engine)

	inputData := tensor.Zeros(2, 2)
	inputData.Data = []float64{10, 20, 30, 40}
	input := graph.NewNode(inputData, nil, nil)

	output := in.Forward(input)

	if len(output.Value.Shape) != 2 || output.Value.Shape[0] != 2 || output.Value.Shape[1] != 2 {
		t.Fatalf("output shape = %v, want [2 2]", output.Value.Shape)
	}

	for i, want := range []float64{0, 0, 0, 0} {
		if math.Abs(output.Value.Data[i]-want) > 1e-4 {
			t.Errorf("output[%d] = %v, want %v", i, output.Value.Data[i], want)
		}
	}
}

func TestInstanceNormParams(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(6, engine)

	params := in.Params()
	if len(params) != 2 {
		t.Fatalf("expected 2 params, got %d", len(params))
	}
	for i := range 6 {
		if params[0].Value.Data[i] != 1.0 {
			t.Errorf("gamma[%d] = %v, want 1", i, params[0].Value.Data[i])
		}
		if params[1].Value.Data[i] != 0.0 {
			t.Errorf("beta[%d] = %v, want 0", i, params[1].Value.Data[i])
		}
	}
}

func TestInstanceNormGammaBeta4D(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(2, engine)
	params := in.Params()
	params[0].Value.Data = []float64{2.0, 3.0}
	params[1].Value.Data = []float64{1.0, -1.0}

	inputData := tensor.Zeros(1, 2, 1, 2)
	inputData.Data = []float64{0, 2, 4, 8}
	input := graph.NewNode(inputData, nil, nil)

	output := in.Forward(input)

	want := []float64{
		2.0*(-1.0) + 1.0,
		2.0*1.0 + 1.0,
		3.0*(-1.0) + (-1.0),
		3.0*1.0 + (-1.0),
	}
	for i, w := range want {
		if math.Abs(output.Value.Data[i]-w) > 1e-4 {
			t.Errorf("output[%d] = %v, want %v", i, output.Value.Data[i], w)
		}
	}
}

func TestInstanceNormBackward4D(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(4, engine)

	xData := tensor.Randn([]int{2, 4, 3, 3}, 11)
	x := engine.RequireGrad(xData)

	output := in.Forward(x)
	if output.Operation == nil {
		t.Fatal("expected groupNormOp on output")
	}

	engine.Backward(output)

	if x.Grad == nil {
		t.Fatal("expected gradient on 4D input")
	}
	params := in.Params()
	if params[0].Grad == nil || params[1].Grad == nil {
		t.Fatal("expected gradients on gamma and beta")
	}
}

func TestInstanceNormBackward2D(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(3, engine)

	xData := tensor.Zeros(2, 3)
	for i := range xData.Data {
		xData.Data[i] = float64(i) + 0.25
	}
	x := engine.RequireGrad(xData)

	output := in.Forward(x)
	engine.Backward(output)

	if x.Grad == nil {
		t.Fatal("expected gradient on 2D input")
	}
}

func TestInstanceNormGradCheck4D(t *testing.T) {
	proto := graph.NewNode(tensor.Zeros(1, 4, 2, 2), nil, nil)

	build := func(e *autograd.Engine, inputs []*graph.Node) *graph.Node {
		inst := NewInstanceNorm(4, e)
		x := e.RequireGrad(copyTensor(inputs[0].Value))
		return inst.Forward(x)
	}

	if !autograd.CheckGradientEngine(build, []*graph.Node{proto}, 1e-5, 1e-3) {
		t.Error("grad check failed for InstanceNorm 4D")
	}
}

func TestInstanceNormInvalidNumChannels(t *testing.T) {
	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic when numChannels <= 0")
		}
	}()
	NewInstanceNorm(0, autograd.NewEngine())
}

func TestInstanceNormInvalidChannels(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(4, engine)

	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic for channel mismatch")
		}
	}()

	input := graph.NewNode(tensor.Zeros(2, 6, 2, 2), nil, nil)
	in.Forward(input)
}

func TestInstanceNormInvalidShape(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(4, engine)

	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic for 3D input")
		}
	}()

	input := graph.NewNode(tensor.Zeros(2, 4, 3), nil, nil)
	in.Forward(input)
}

func TestInstanceNormNilInput(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(4, engine)

	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic for nil input")
		}
	}()
	in.Forward(nil)
}

func TestInstanceNormSetEpsilon(t *testing.T) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(4, engine)
	if in.inner.eps != 1e-5 {
		t.Fatalf("default eps = %v", in.inner.eps)
	}
	in.SetEpsilon(1e-3)
	if in.inner.eps != 1e-3 {
		t.Errorf("eps = %v, want 1e-3", in.inner.eps)
	}
}

func BenchmarkInstanceNormForward4D(b *testing.B) {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(64, engine)
	input := graph.NewNode(tensor.Randn([]int{8, 64, 28, 28}, 1), nil, nil)

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		in.Forward(input)
	}
}

func ExampleInstanceNorm() {
	engine := autograd.NewEngine()
	in := NewInstanceNorm(2, engine)

	inputData := tensor.Zeros(1, 2, 1, 2)
	inputData.Data = []float64{1, 3, 10, 30}
	input := graph.NewNode(inputData, nil, nil)

	output := in.Forward(input)
	fmt.Printf("output shape: %v\n", output.Value.Shape)
	fmt.Printf("num params: %d\n", len(in.Params()))
}

func instanceIndex4D(batchSize, numChannels, height, width, n, c, h, w int) int {
	_ = batchSize
	return ((n*numChannels+c)*height+h)*width + w
}

func instanceMeanVar4D(data []float64, batchSize, numChannels, height, width, n, c int) (mean, variance float64) {
	count := float64(height * width)
	sum := 0.0
	for h := range height {
		for w := range width {
			idx := instanceIndex4D(batchSize, numChannels, height, width, n, c, h, w)
			sum += data[idx]
		}
	}
	mean = sum / count
	sumSq := 0.0
	for h := range height {
		for w := range width {
			idx := instanceIndex4D(batchSize, numChannels, height, width, n, c, h, w)
			diff := data[idx] - mean
			sumSq += diff * diff
		}
	}
	variance = sumSq / count
	return mean, variance
}
