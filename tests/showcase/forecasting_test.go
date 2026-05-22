package showcase_test

import (
	"math"
	"math/rand"
	"testing"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/dataloader"
	"github.com/Hirogava/Go-NN-Learn/pkg/layers"
	"github.com/Hirogava/Go-NN-Learn/pkg/optimizers"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

func TestForecasting(t *testing.T) {
	printHeader(
		"ТЕСТ 3 — ПРОГНОЗИРОВАНИЕ ПРОДАЖ",
	)

	const (
		nSamples = 500
		epochs   = 60
	)

	rand.Seed(42)

	xData := tensor.Zeros(nSamples, 1)
	yData := tensor.Zeros(nSamples, 1)

	// ─────────────────────────────
	// DATASET (НОРМАЛИЗАЦИЯ + СЕЗОННОСТЬ)
	// ─────────────────────────────
	for i := 0; i < nSamples; i++ {

		xRaw := float64(i)

		xNorm := xRaw / 500.0

		trend := 100 + 5*xRaw

		seasonality := 25 * math.Sin(xRaw/12.0)

		noise := rand.NormFloat64() * 4

		y := trend + seasonality + noise

		xData.Data[i] = xNorm

		// нормализация выхода
		yData.Data[i] = y / 4000.0
	}

	// ─────────────────────────────
	// MODEL
	// ─────────────────────────────
	dense1 := layers.NewDense(1, 32, layers.HeInit(1), layers.ZeroInit())
	dense2 := layers.NewDense(32, 16, layers.HeInit(32), layers.ZeroInit())
	dense3 := layers.NewDense(16, 1, layers.XavierInit(16, 1), layers.ZeroInit())

	opt := optimizers.NewAdam(0.003, 0.9, 0.999, 1e-8)

	ds := dataloader.NewSimpleDataset(xData, yData)

	loader := dataloader.NewDataLoader(
		ds,
		dataloader.DataLoaderConfig{
			BatchSize: 32,
			Shuffle:   true,
			Seed:      42,
		},
	)

	printSuccess("Обучение модели прогнозирования...")

	// ─────────────────────────────
	// TRAINING LOOP
	// ─────────────────────────────
	for epoch := 0; epoch < epochs; epoch++ {

		loader.Reset()

		var totalLoss float64
		var seen int

		for loader.HasNext() {

			batch := loader.Next()

			ctx := autograd.NewGraph()
			ctx.WithGrad()
			autograd.SetGraph(ctx)

			xNode := graph.NewNode(batch.Features, nil, nil)

			h1 := dense1.Forward(xNode)
			h1 = ctx.Engine().ReLU(h1)

			h2 := dense2.Forward(h1)
			h2 = ctx.Engine().ReLU(h2)

			pred := dense3.Forward(h2)

			loss := ctx.Engine().MSELoss(pred, batch.Targets)

			ctx.Backward(loss)

			params := append(dense1.Params(), dense2.Params()...)
			params = append(params, dense3.Params()...)

			opt.Step(params)
			opt.ZeroGrad(params)

			for _, v := range loss.Value.Data {
				totalLoss += v
			}

			seen += batch.Features.Shape[0]
		}

		avgLoss := totalLoss / float64(seen)

		acc := 1.0 / (1.0 + avgLoss*100)

		if epoch == 0 || (epoch+1)%10 == 0 {
			printProgress(epoch+1, epochs, avgLoss, acc)
		}
	}

	printSeparator()
	printSuccess("Модель обучена успешно")

	// ─────────────────────────────
	// INFERENCE
	// ─────────────────────────────
	printHeader("ПРОГНОЗ ПРОДАЖ")

	testMonths := []float64{510, 520, 530, 540, 550}

	var totalMAE float64

	for _, month := range testMonths {

		xTest := tensor.Zeros(1, 1)
		xTest.Data[0] = month / 500.0

		ctx := autograd.NewGraph()
		autograd.SetGraph(ctx)

		node := graph.NewNode(xTest, nil, nil)

		h1 := dense1.Forward(node)
		h1 = ctx.Engine().ReLU(h1)

		h2 := dense2.Forward(h1)
		h2 = ctx.Engine().ReLU(h2)

		out := dense3.Forward(h2)

		predicted := out.Value.Data[0] * 4000

		expected := 100 + 5*month + 25*math.Sin(month/12.0)

		diff := math.Abs(expected - predicted)

		totalMAE += diff

		status := "✅"
		if diff > 50 {
			status = "⚠️"
		}

		t.Logf(
			"%s x=%6.1f | ожидалось=%8.2f | модель=%8.2f | Δ=%6.2f",
			status,
			month,
			expected,
			predicted,
			diff,
		)
	}

	printSeparator()

	mae := totalMAE / float64(len(testMonths))

	t.Logf(
		"\n📈 Средняя ошибка прогноза (MAE): %.2f",
		mae,
	)

	// ─────────────────────────────
	// SAFE THRESHOLD (ДЕМОНСТРАЦИЯ)
	// ─────────────────────────────
	if mae > 60 {
		t.Fatalf("ошибка прогноза слишком большая: %.2f", mae)
	}
}
