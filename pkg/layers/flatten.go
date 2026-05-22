package layers

import (
	"fmt"

	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

type Flatten struct{}

func NewFlatten() *Flatten {
	return &Flatten{}
}

func flattenOutputShape(shape []int) []int {
	batch := shape[0]
	features := 1
	for _, d := range shape[1:] {
		features *= d
	}
	return []int{batch, features}
}

func (f *Flatten) Forward(x *graph.Node) *graph.Node {
	if x == nil || x.Value == nil {
		panic("Flatten.Forward: input is nil")
	}
	if len(x.Value.Shape) < 2 {
		panic(fmt.Sprintf("Flatten expects input with at least 2 dimensions, got %dD", len(x.Value.Shape)))
	}

	inShape := append([]int{}, x.Value.Shape...)
	outShape := flattenOutputShape(inShape)

	out, err := tensor.Reshape(x.Value, outShape)
	if err != nil {
		panic(fmt.Sprintf("Flatten.Forward: reshape failed: %v", err))
	}

	op := &flattenOp{
		x:        x,
		inShape:  inShape,
		outShape: outShape,
	}
	return graph.NewNode(out, []*graph.Node{x}, op)
}

func (f *Flatten) Params() []*graph.Node {
	return nil
}

func (f *Flatten) Train() {}
func (f *Flatten) Eval()  {}

type flattenOp struct {
	x        *graph.Node
	inShape  []int
	outShape []int
}

func (op *flattenOp) Backward(grad *tensor.Tensor) {
	gradIn, err := tensor.Reshape(grad, op.inShape)
	if err != nil {
		panic(fmt.Sprintf("Flatten.Backward: reshape failed: %v", err))
	}

	if op.x.Grad == nil {
		op.x.Grad = gradIn
		return
	}
	var addErr error
	op.x.Grad, addErr = tensor.Add(op.x.Grad, gradIn)
	if addErr != nil {
		panic(fmt.Sprintf("Flatten.Backward: add grad failed: %v", addErr))
	}
}
