package showcase_test

import (
	"math/rand"
	"testing"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/dataloader"
	"github.com/Hirogava/Go-NN-Learn/pkg/layers"
	"github.com/Hirogava/Go-NN-Learn/pkg/metrics"
	"github.com/Hirogava/Go-NN-Learn/pkg/optimizers"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

func TestImageClassification(t *testing.T) {
	printHeader("ТЕСТ 4 — КЛАССИФИКАЦИЯ ИЗОБРАЖЕНИЙ (КОМПЬЮТЕРНОЕ ЗРЕНИЕ)")

	const (
		imgSize   = 64 // 8x8
		nClasses  = 3
		nTrain    = 900
		nTest     = 120
		epochs    = 35
		batchSize = 32
	)

	classNames := []string{
		"горизонтальная линия",
		"вертикальная линия",
		"крест",
	}

	rand.Seed(42)

	// ─────────────────────────────────────────────
	// Генерация synthetic images
	// ─────────────────────────────────────────────

	makeImage := func(class int) []float64 {
		img := make([]float64, imgSize)

		switch class {

		// горизонтальная линия
		case 0:
			row := rand.Intn(8)

			for c := 0; c < 8; c++ {
				img[row*8+c] = 1.0
			}

		// вертикальная линия
		case 1:
			col := rand.Intn(8)

			for r := 0; r < 8; r++ {
				img[r*8+col] = 1.0
			}

		// крест (X)
		case 2:
			for i := 0; i < 8; i++ {
				img[i*8+i] = 1.0
				img[i*8+(7-i)] = 1.0
			}
		}

		// шум для realism
		for i := range img {
			img[i] += rand.Float64() * 0.15
		}

		return img
	}

	makeDataset := func(
		n int,
	) (*tensor.Tensor, *tensor.Tensor) {

		x := tensor.Zeros(n, imgSize)
		y := tensor.Zeros(n, nClasses)

		for i := 0; i < n; i++ {
			label := rand.Intn(nClasses)

			img := makeImage(label)

			copy(
				x.Data[i*imgSize:(i+1)*imgSize],
				img,
			)

			y.Data[i*y.Strides[0]+label] = 1
		}

		return x, y
	}

	xTrain, yTrain := makeDataset(
		nTrain,
	)

	xTest, yTest := makeDataset(
		nTest,
	)

	// ─────────────────────────────────────────────
	// Модель
	// ─────────────────────────────────────────────

	dense1 := layers.NewDense(
		imgSize,
		32,
		layers.HeInit(imgSize),
		layers.ZeroInit(),
	)

	dense2 := layers.NewDense(
		32,
		16,
		layers.HeInit(32),
		layers.ZeroInit(),
	)

	dense3 := layers.NewDense(
		16,
		nClasses,
		layers.XavierInit(
			16,
			nClasses,
		),
		layers.ZeroInit(),
	)

	opt := optimizers.NewAdam(
		0.003,
		0.9,
		0.999,
		1e-8,
	)

	ds := dataloader.NewSimpleDataset(
		xTrain,
		yTrain,
	)

	loader := dataloader.NewDataLoader(
		ds,
		dataloader.DataLoaderConfig{
			BatchSize: batchSize,
			Shuffle:   true,
			Seed:      42,
		},
	)

	printSuccess(
		"Обучение модели компьютерного зрения...",
	)

	// ─────────────────────────────────────────────
	// TRAIN
	// ─────────────────────────────────────────────

	for epoch := 0; epoch < epochs; epoch++ {

		loader.Reset()

		acc := metrics.NewAccuracy()

		var totalLoss float64
		var seen int

		for loader.HasNext() {
			batch := loader.Next()

			ctx := autograd.NewGraph()
			ctx.WithGrad()
			autograd.SetGraph(ctx)

			xNode := graph.NewNode(
				batch.Features,
				nil,
				nil,
			)

			h1 := dense1.Forward(xNode)
			h1 = ctx.Engine().ReLU(h1)

			h2 := dense2.Forward(h1)
			h2 = ctx.Engine().ReLU(h2)

			logits := dense3.Forward(h2)

			loss := ctx.Engine().
				SoftmaxCrossEntropy(
					logits,
					batch.Targets,
				)

			ctx.Backward(loss)

			params := append(
				dense1.Params(),
				dense2.Params()...,
			)

			params = append(
				params,
				dense3.Params()...,
			)

			opt.Step(params)
			opt.ZeroGrad(params)

			preds := argmaxRows(
				logits.Value,
			)

			truth := oneHotToFloat(
				batch.Targets,
			)

			_ = acc.Update(
				preds,
				truth,
			)

			for _, v := range loss.Value.Data {
				totalLoss += v
			}

			seen +=
				batch.Features.Shape[0]
		}

		avgLoss :=
			totalLoss / float64(seen)

		if (epoch+1)%5 == 0 ||
			epoch == 0 {

			printProgress(
				epoch+1,
				epochs,
				avgLoss,
				acc.Value(),
			)
		}
	}

	printSeparator()

	printSuccess(
		"Модель успешно обучена",
	)

	// ─────────────────────────────────────────────
	// TEST
	// ─────────────────────────────────────────────

	ctx := autograd.NewGraph()
	autograd.SetGraph(ctx)

	xNode := graph.NewNode(
		xTest,
		nil,
		nil,
	)

	h1 := dense1.Forward(xNode)
	h1 = ctx.Engine().ReLU(h1)

	h2 := dense2.Forward(h1)
	h2 = ctx.Engine().ReLU(h2)

	logits := dense3.Forward(h2)

	preds := argmaxRows(
		logits.Value,
	)

	truth := oneHotToFloat(
		yTest,
	)

	testAcc := metrics.NewAccuracy()

	_ = testAcc.Update(
		preds,
		truth,
	)

	printHeader(
		"ТЕСТОВЫЕ ИЗОБРАЖЕНИЯ",
	)

	shown := 0

	for i := 0; i < nTest &&
		shown < 8; i++ {

		predClass := int(preds[i])
		trueClass := int(truth[i])

		ok := predClass ==
			trueClass

		img := xTest.Data[i*imgSize : (i+1)*imgSize]

		printImagePrediction(
			img,
			classNames[trueClass],
			classNames[predClass],
			ok,
		)

		shown++
	}

	printSeparator()

	t.Logf(
		"\n🧠 Accuracy модели: %.2f%%",
		testAcc.Value()*100,
	)

	if testAcc.Value() < 0.90 {
		t.Fatalf(
			"accuracy слишком низкая: %.2f%%",
			testAcc.Value()*100,
		)
	}
}
