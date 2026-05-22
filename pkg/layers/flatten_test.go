package layers

import (
	"reflect"
	"testing"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

func TestFlattenForward_4D(t *testing.T) {
	flatten := NewFlatten()
	input := &graph.Node{
		Value: &tensor.Tensor{
			Data: []float64{
				1, 2,
				3, 4,
				5, 6,
				7, 8,
			},
			Shape:   []int{1, 2, 2, 2},
			Strides: []int{8, 4, 2, 1},
		},
	}

	out := flatten.Forward(input)

	expectedShape := []int{1, 8}
	if !reflect.DeepEqual(out.Value.Shape, expectedShape) {
		t.Fatalf("expected shape %v, got %v", expectedShape, out.Value.Shape)
	}

	expectedData := []float64{1, 2, 3, 4, 5, 6, 7, 8}
	if !reflect.DeepEqual(out.Value.Data, expectedData) {
		t.Fatalf("expected data %v, got %v", expectedData, out.Value.Data)
	}
}

func TestFlattenForward_3D(t *testing.T) {
	flatten := NewFlatten()
	input := &graph.Node{
		Value: &tensor.Tensor{
			Data:    []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
			Shape:   []int{2, 3, 2},
			Strides: []int{6, 2, 1},
		},
	}

	out := flatten.Forward(input)

	expectedShape := []int{2, 6}
	if !reflect.DeepEqual(out.Value.Shape, expectedShape) {
		t.Fatalf("expected shape %v, got %v", expectedShape, out.Value.Shape)
	}

	expectedData := []float64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
	if !reflect.DeepEqual(out.Value.Data, expectedData) {
		t.Fatalf("expected data %v, got %v", expectedData, out.Value.Data)
	}
}

func TestFlattenForward_2DIdentity(t *testing.T) {
	flatten := NewFlatten()
	input := &graph.Node{
		Value: &tensor.Tensor{
			Data:    []float64{1, 2, 3, 4},
			Shape:   []int{2, 2},
			Strides: []int{2, 1},
		},
	}

	out := flatten.Forward(input)

	expectedShape := []int{2, 2}
	if !reflect.DeepEqual(out.Value.Shape, expectedShape) {
		t.Fatalf("expected shape %v, got %v", expectedShape, out.Value.Shape)
	}
	if !reflect.DeepEqual(out.Value.Data, input.Value.Data) {
		t.Fatalf("expected data %v, got %v", input.Value.Data, out.Value.Data)
	}
}

func TestFlattenForward_Batch(t *testing.T) {
	flatten := NewFlatten()
	input := &graph.Node{
		Value: &tensor.Tensor{
			Data: []float64{
				1, 2, 3, 4,
				5, 6, 7, 8,
			},
			Shape:   []int{2, 2, 2},
			Strides: []int{4, 2, 1},
		},
	}

	out := flatten.Forward(input)

	expectedShape := []int{2, 4}
	if !reflect.DeepEqual(out.Value.Shape, expectedShape) {
		t.Fatalf("expected shape %v, got %v", expectedShape, out.Value.Shape)
	}
}

func TestFlattenBackward(t *testing.T) {
	autograd.SetGraph(autograd.NewGraph())
	defer autograd.ClearGraph()

	flatten := NewFlatten()
	ctx := autograd.GetGraph()
	input := ctx.RequireGrad(&tensor.Tensor{
		Data: []float64{
			1, 2,
			3, 4,
			5, 6,
			7, 8,
		},
		Shape:   []int{1, 2, 2, 2},
		Strides: []int{8, 4, 2, 1},
	})

	out := flatten.Forward(input)
	if out.Operation == nil {
		t.Fatal("Operation is nil")
	}

	grad := &tensor.Tensor{
		Data:    []float64{1, 1, 1, 1, 1, 1, 1, 1},
		Shape:   []int{1, 8},
		Strides: []int{8, 1},
	}
	out.Operation.Backward(grad)

	expectedGrad := []float64{1, 1, 1, 1, 1, 1, 1, 1}
	if !reflect.DeepEqual(input.Grad.Data, expectedGrad) {
		t.Fatalf("expected grad %v, got %v", expectedGrad, input.Grad.Data)
	}
}

func TestFlattenGradCheck4D(t *testing.T) {
	proto := graph.NewNode(tensor.Zeros(1, 2, 2, 2), nil, nil)

	build := func(e *autograd.Engine, inputs []*graph.Node) *graph.Node {
		return NewFlatten().Forward(inputs[0])
	}

	if !autograd.CheckGradientEngine(build, []*graph.Node{proto}, 1e-5, 1e-3) {
		t.Error("grad check failed for Flatten 4D")
	}
}

func TestFlattenGradCheck3D(t *testing.T) {
	proto := graph.NewNode(tensor.Zeros(2, 3, 2), nil, nil)

	build := func(e *autograd.Engine, inputs []*graph.Node) *graph.Node {
		return NewFlatten().Forward(inputs[0])
	}

	if !autograd.CheckGradientEngine(build, []*graph.Node{proto}, 1e-5, 1e-3) {
		t.Error("grad check failed for Flatten 3D")
	}
}

func TestFlattenInvalidInput(t *testing.T) {
	flatten := NewFlatten()
	input := &graph.Node{
		Value: &tensor.Tensor{
			Data:    []float64{1, 2, 3},
			Shape:   []int{3},
			Strides: []int{1},
		},
	}

	defer func() {
		if r := recover(); r == nil {
			t.Fatal("expected panic for 1D input")
		}
	}()
	flatten.Forward(input)
}
