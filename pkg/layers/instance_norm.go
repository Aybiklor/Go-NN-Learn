package layers

import (
	"fmt"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

type InstanceNorm struct {
	numChannels int
	inner       *GroupNorm
}

func NewInstanceNorm(numChannels int, engine *autograd.Engine) *InstanceNorm {
	if numChannels <= 0 {
		panic("InstanceNorm: numChannels must be positive")
	}
	return &InstanceNorm{
		numChannels: numChannels,
		inner:       NewGroupNorm(numChannels, numChannels, engine),
	}
}

func (in *InstanceNorm) Forward(x *graph.Node) *graph.Node {
	if x == nil || x.Value == nil {
		panic("InstanceNorm.Forward: input is nil")
	}
	shape := x.Value.Shape
	switch len(shape) {
	case 2, 4:
		return in.inner.Forward(x)
	default:
		panic(fmt.Sprintf("InstanceNorm expects 2D [N,C] or 4D [N,C,H,W] input, got %dD", len(shape)))
	}
}

func (in *InstanceNorm) Params() []*graph.Node {
	return in.inner.Params()
}

func (in *InstanceNorm) Train() { in.inner.Train() }
func (in *InstanceNorm) Eval()  { in.inner.Eval() }

func (in *InstanceNorm) SetEpsilon(eps float64) {
	in.inner.SetEpsilon(eps)
}
