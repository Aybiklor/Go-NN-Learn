package showcase_test

import (
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"github.com/Hirogava/Go-NN-Learn/pkg/autograd"
	"github.com/Hirogava/Go-NN-Learn/pkg/dataloader"
	"github.com/Hirogava/Go-NN-Learn/pkg/layers"
	"github.com/Hirogava/Go-NN-Learn/pkg/metrics"
	"github.com/Hirogava/Go-NN-Learn/pkg/optimizers"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
	"github.com/Hirogava/Go-NN-Learn/pkg/tensor/graph"
)

func TestRealImageClassification(t *testing.T) {
	printHeader("ТЕСТ 5 — КЛАССИФИКАЦИЯ РЕАЛЬНЫХ ИЗОБРАЖЕНИЙ")

	const (
		imgW   = 24
		imgH   = 24
		epochs = 50
	)

	inputSize := imgW * imgH * 3

	rng := rand.New(rand.NewSource(42))

	root := "data"

	classNames := []string{
		"cats",
		"dogs",
		"parrots",
	}

	nClasses := len(classNames)

	var (
		trainSamples [][]float64
		trainLabels  []int

		testSamples [][]float64
		testLabels  []int

		testPaths []string
	)

	printSuccess("Загрузка изображений...")

	for classID, className := range classNames {
		dir := filepath.Join(root, className)

		files, err := os.ReadDir(dir)
		if err != nil {
			t.Fatalf("ошибка чтения %s: %v", dir, err)
		}

		classSamples := make([][]float64, 0, len(files))

		for _, file := range files {
			if file.IsDir() {
				continue
			}

			path := filepath.Join(dir, file.Name())

			img, err := loadImage(path)
			if err != nil {
				t.Logf("skip %s: %v", file.Name(), err)
				continue
			}

			vec := imageToTensor(img, imgW, imgH)
			classSamples = append(classSamples, vec)
		}

		rng.Shuffle(len(classSamples), func(i, j int) {
			classSamples[i], classSamples[j] = classSamples[j], classSamples[i]
		})

		split := int(float64(len(classSamples)) * 0.8)
		if split < 1 && len(classSamples) > 1 {
			split = 1
		}
		if len(classSamples) > 1 && split >= len(classSamples) {
			split = len(classSamples) - 1
		}

		for i, vec := range classSamples {

			path := filepath.Join(
				dir,
				files[i].Name(),
			)

			if i < split {

				trainSamples = append(
					trainSamples,
					vec,
				)

				trainLabels = append(
					trainLabels,
					classID,
				)

			} else {

				testSamples = append(
					testSamples,
					vec,
				)

				testLabels = append(
					testLabels,
					classID,
				)

				testPaths = append(
					testPaths,
					path,
				)
			}
		}

		t.Logf("📁 %s: train=%d test=%d", className, split, len(classSamples)-split)
	}

	if len(trainSamples) == 0 {
		t.Fatal("train dataset пуст")
	}
	if len(testSamples) == 0 {
		t.Fatal("test dataset пуст")
	}

	// Простая аугментация: горизонтальный флип для train.
	augTrainSamples := make([][]float64, 0, len(trainSamples)*2)
	augTrainLabels := make([]int, 0, len(trainLabels)*2)

	for i, sample := range trainSamples {
		augTrainSamples = append(augTrainSamples, sample)
		augTrainLabels = append(augTrainLabels, trainLabels[i])

		flipped := flipHorizontal(sample, imgW, imgH)
		augTrainSamples = append(augTrainSamples, flipped)
		augTrainLabels = append(augTrainLabels, trainLabels[i])
	}

	trainSamples = augTrainSamples
	trainLabels = augTrainLabels

	mean, std := computeMeanStd(trainSamples)
	normalizeSamples(trainSamples, mean, std)
	normalizeSamples(testSamples, mean, std)

	printSuccess(fmt.Sprintf("Изображений в train: %d", len(trainSamples)))
	printSuccess(fmt.Sprintf("Изображений в test: %d", len(testSamples)))

	xTrain, yTrain := buildTensors(trainSamples, trainLabels, inputSize, nClasses)
	xTest, yTest := buildTensors(testSamples, testLabels, inputSize, nClasses)

	batchSize := min(16, len(trainSamples))
	if batchSize < 1 {
		batchSize = 1
	}

	// ─────────────────────────────
	// MODEL
	// ─────────────────────────────

	dense1 := layers.NewDense(
		inputSize,
		128,
		layers.HeInit(inputSize),
		layers.ZeroInit(),
	)

	dense2 := layers.NewDense(
		128,
		64,
		layers.HeInit(128),
		layers.ZeroInit(),
	)

	dense3 := layers.NewDense(
		64,
		nClasses,
		layers.XavierInit(64, nClasses),
		layers.ZeroInit(),
	)

	opt := optimizers.NewAdam(
		0.0015,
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

	printSuccess("Обучение модели...")

	for epoch := 0; epoch < epochs; epoch++ {
		loader.Reset()

		acc := metrics.NewAccuracy()

		var (
			totalLoss float64
			seen      int
		)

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

			loss := ctx.Engine().SoftmaxCrossEntropy(
				logits,
				batch.Targets,
			)

			ctx.Backward(loss)

			params := append(dense1.Params(), dense2.Params()...)
			params = append(params, dense3.Params()...)

			opt.Step(params)
			opt.ZeroGrad(params)

			preds := argmaxRows(logits.Value)
			truth := oneHotToFloat(batch.Targets)

			_ = acc.Update(preds, truth)

			for _, v := range loss.Value.Data {
				totalLoss += v
			}

			seen += batch.Features.Shape[0]
		}

		avgLoss := totalLoss / float64(seen)

		if epoch == 0 || (epoch+1)%5 == 0 {
			printProgress(epoch+1, epochs, avgLoss, acc.Value())
		}
	}

	printSeparator()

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

	debugRoot :=
		"debug_predictions"

	_ = os.RemoveAll(
		debugRoot,
	)

	correctRoot :=
		filepath.Join(
			debugRoot,
			"correct",
		)

	wrongRoot :=
		filepath.Join(
			debugRoot,
			"wrong",
		)

	_ = os.MkdirAll(
		correctRoot,
		0755,
	)

	_ = os.MkdirAll(
		wrongRoot,
		0755,
	)

	confusion :=
		make(
			[][]int,
			nClasses,
		)

	for i := range confusion {
		confusion[i] =
			make(
				[]int,
				nClasses,
			)
	}

	perClassCorrect :=
		make(
			[]int,
			nClasses,
		)

	perClassTotal :=
		make(
			[]int,
			nClasses,
		)

	correct := 0

	t.Log(
		"\n📷 Predictions:",
	)

	for i := range preds {

		trueClass :=
			int(truth[i])

		predClass :=
			int(preds[i])

		confusion[trueClass][predClass]++

		perClassTotal[trueClass]++

		isCorrect :=
			trueClass ==
				predClass

		status := "✘"

		if isCorrect {

			status = "✔"

			correct++

			perClassCorrect[trueClass]++
		}

		t.Logf(
			"%s sample=%02d pred=%-8s truth=%-8s",
			status,
			i,
			classNames[predClass],
			classNames[trueClass],
		)

		if i >= len(testPaths) {
			continue
		}

		srcPath :=
			testPaths[i]

		fileName :=
			filepath.Base(
				srcPath,
			)

		var dstDir string

		if isCorrect {

			dstDir =
				filepath.Join(
					correctRoot,
					classNames[trueClass],
				)

		} else {

			dstDir =
				filepath.Join(
					wrongRoot,
					fmt.Sprintf(
						"%s_as_%s",
						classNames[trueClass],
						classNames[predClass],
					),
				)
		}

		_ = os.MkdirAll(
			dstDir,
			0755,
		)

		dstPath :=
			filepath.Join(
				dstDir,
				fileName,
			)

		copyFile(
			srcPath,
			dstPath,
		)
	}

	printSeparator()

	t.Logf(
		"\n━━━ Accuracy модели: %.2f%% (%d/%d)",
		testAcc.Value()*100,
		correct,
		len(preds),
	)

	t.Log(
		"\n━━━ Confusion Matrix",
	)

	header :=
		"truth\\pred\t"

	for _, c := range classNames {

		header +=
			c + "\t"
	}

	t.Log(header)

	for i, row := range confusion {

		line :=
			classNames[i] +
				"\t"

		for _, v := range row {

			line +=
				fmt.Sprintf(
					"%d\t",
					v,
				)
		}

		t.Log(line)
	}

	t.Log(
		"\n━━━ Accuracy per class",
	)

	for i := range classNames {

		acc :=
			float64(
				perClassCorrect[i],
			) /
				float64(
					perClassTotal[i],
				)

		t.Logf(
			"%s: %.2f%% (%d/%d)",
			classNames[i],
			acc*100,
			perClassCorrect[i],
			perClassTotal[i],
		)
	}

	t.Logf(
		"\nDebug images saved: %s",
		debugRoot,
	)

	if len(testSamples) >= 6 &&
		testAcc.Value() < 0.45 {

		t.Fatalf(
			"accuracy слишком низкая: %.2f%%",
			testAcc.Value()*100,
		)
	}
}

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	return img, err
}

func imageToTensor(img image.Image, w int, h int) []float64 {
	bounds := img.Bounds()

	out := make([]float64, w*h*3)
	idx := 0

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			srcX := bounds.Min.X + x*bounds.Dx()/w
			srcY := bounds.Min.Y + y*bounds.Dy()/h

			r, g, b, _ := img.At(srcX, srcY).RGBA()

			out[idx] = float64(r>>8) / 255.0
			idx++
			out[idx] = float64(g>>8) / 255.0
			idx++
			out[idx] = float64(b>>8) / 255.0
			idx++
		}
	}

	return out
}

func flipHorizontal(src []float64, w int, h int) []float64 {
	dst := make([]float64, len(src))

	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			srcX := w - 1 - x

			srcIdx := (y*w + srcX) * 3
			dstIdx := (y*w + x) * 3

			dst[dstIdx] = src[srcIdx]
			dst[dstIdx+1] = src[srcIdx+1]
			dst[dstIdx+2] = src[srcIdx+2]
		}
	}

	return dst
}

func computeMeanStd(samples [][]float64) ([]float64, []float64) {
	if len(samples) == 0 {
		return nil, nil
	}

	nFeat := len(samples[0])
	mean := make([]float64, nFeat)
	std := make([]float64, nFeat)

	for _, sample := range samples {
		for i, v := range sample {
			mean[i] += v
		}
	}

	invN := 1.0 / float64(len(samples))
	for i := range mean {
		mean[i] *= invN
	}

	for _, sample := range samples {
		for i, v := range sample {
			d := v - mean[i]
			std[i] += d * d
		}
	}

	for i := range std {
		std[i] = math.Sqrt(std[i] * invN)
		if std[i] < 1e-6 {
			std[i] = 1.0
		}
	}

	return mean, std
}

func normalizeSamples(samples [][]float64, mean, std []float64) {
	for _, sample := range samples {
		for i := range sample {
			sample[i] = (sample[i] - mean[i]) / std[i]
		}
	}
}

func buildTensors(samples [][]float64, labels []int, inputSize int, nClasses int) (*tensor.Tensor, *tensor.Tensor) {
	x := tensor.Zeros(len(samples), inputSize)
	y := tensor.Zeros(len(samples), nClasses)

	for i, sample := range samples {
		copy(x.Data[i*inputSize:(i+1)*inputSize], sample)

		rowStart := i * y.Strides[0]
		y.Data[rowStart+labels[i]] = 1
	}

	return x, y
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
func copyFile(
	src,
	dst string,
) error {

	in, err :=
		os.Open(src)

	if err != nil {
		return err
	}

	defer in.Close()

	out, err :=
		os.Create(dst)

	if err != nil {
		return err
	}

	defer out.Close()

	_, err =
		io.Copy(
			out,
			in,
		)

	return err
}
