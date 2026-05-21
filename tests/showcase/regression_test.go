package showcase_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/layers"
	"github.com/Hirogava/Go-NN-Learn/pkg/optimizers"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
)

func TestRegressionForecast(t *testing.T) {
	rng := rand.New(rand.NewSource(42))

	const features = 3
	const samples = 1000

	x := make([]float64, samples*features)
	y := make([]float64, samples)

	for i := 0; i < samples; i++ {
		x0 := rng.Float64()*4 - 2
		x1 := rng.Float64()*4 - 2
		x2 := rng.Float64()*2 - 1

		x[i*features+0] = x0
		x[i*features+1] = x1
		x[i*features+2] = x2

		y[i] = math.Sin(x0) + 0.5*math.Cos(x1) - 0.3*x2*x2
	}

	initFn := func(dst []float64) {
		for i := range dst {
			dst[i] = rng.NormFloat64() * 0.05
		}
	}

	d1 := layers.NewDense(features, 64, initFn, layers.ZeroInit())
	d2 := layers.NewDense(64, 32, initFn, layers.ZeroInit())
	d3 := layers.NewDense(32, 1, initFn, layers.ZeroInit())

	params := append(d1.Params(), d2.Params()...)
	params = append(params, d3.Params()...)

	opt := optimizers.NewAdam(0.003, 0.9, 0.999, 1e-8)

	batchSize := 32

	for epoch := 0; epoch < 30; epoch++ {
		for start := 0; start < samples; start += batchSize {
			end := start + batchSize
			if end > samples {
				end = samples
			}

			bs := end - start

			bx := make([]float64, bs*features)
			by := make([]float64, bs)

			for i := 0; i < bs; i++ {
				src := start + i
				copy(
					bx[i*features:(i+1)*features],
					x[src*features:(src+1)*features],
				)
				by[i] = y[src]
			}

			engine := autograd.NewEngine()

			input := engine.RequireGrad(&tensor.Tensor{
				Data:    bx,
				Shape:   []int{bs, features},
				Strides: []int{features, 1},
			})

			target := &tensor.Tensor{
				Data:    by,
				Shape:   []int{bs, 1},
				Strides: []int{1, 1},
			}

			h1 := engine.ReLU(d1.Forward(input))
			h2 := engine.ReLU(d2.Forward(h1))
			out := d3.Forward(h2)

			loss := engine.MSELoss(out, target)

			engine.Backward(loss)
			opt.Step(params)
			opt.ZeroGrad(params)
		}
	}

	t.Log("REGRESSION TRAINING COMPLETE")
}
