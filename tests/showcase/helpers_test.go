package showcase_test

import (
	"fmt"
	"math"
	"strings"

	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
)

const (
	consoleWidth = 78
	barWidth     = 24
)

func printHeader(title string) {
	fmt.Println()

	line := strings.Repeat("=", consoleWidth)

	fmt.Println(line)
	fmt.Printf("%s\n", strings.ToUpper(title))
	fmt.Println(line)
}

func printSeparator() {
	fmt.Println(strings.Repeat("-", consoleWidth))
}

func printSuccess(msg string) {
	fmt.Printf("[OK] %s\n", msg)
}

func printWarning(msg string) {
	fmt.Printf("[ПРЕДУПРЕЖДЕНИЕ] %s\n", msg)
}

func buildBar(v float64, width int) string {
	if v < 0 {
		v = 0
	}

	if v > 1 {
		v = 1
	}

	filled := int(v * float64(width))

	return "[" +
		strings.Repeat("█", filled) +
		strings.Repeat("░", width-filled) +
		"]"
}

func confidenceBar(v float64) string {
	if v < 0 {
		v = 0
	}

	if v > 1 {
		v = 1
	}

	return fmt.Sprintf(
		"%s %.1f%%",
		buildBar(v, 20),
		v*100,
	)
}

func printProgress(
	epoch int,
	total int,
	loss float64,
	acc float64,
) {
	fmt.Printf(
		"Эпоха %3d/%d | Loss: %8.5f | Accuracy: %6.2f%% | %s\n",
		epoch,
		total,
		loss,
		acc*100,
		buildBar(acc, barWidth),
	)
}

func printPrediction(
	input string,
	pred string,
	conf float64,
	ok bool,
) {
	status := "ОШИБКА"

	if ok {
		status = "КОРРЕКТНО"
	}

	fmt.Println()

	fmt.Println("Входные данные:")
	fmt.Printf("  \"%s\"\n", input)

	fmt.Printf("Предсказание : %s\n",
		strings.ToUpper(pred))

	fmt.Printf("Уверенность  : %s\n",
		confidenceBar(conf))

	fmt.Printf("Статус       : %s\n",
		status)
}

func printForecast(
	x float64,
	expected float64,
	predicted float64,
) {
	diff := math.Abs(expected - predicted)

	status := "КОРРЕКТНО"

	if diff > 8 {
		status = "ТРЕБУЕТ ПРОВЕРКИ"
	}

	fmt.Printf(
		"Период: %6.1f | Ожидалось: %8.2f | Модель: %8.2f | Ошибка: %6.2f | %s\n",
		x,
		expected,
		predicted,
		diff,
		status,
	)
}

func printImage8x8(
	data []float64,
	title string,
) {
	fmt.Println()
	fmt.Printf("%s\n", title)

	fmt.Println("┌────────────────┐")

	for r := 0; r < 8; r++ {

		fmt.Print("│ ")

		for c := 0; c < 8; c++ {

			v := data[r*8+c]

			switch {

			case v > 0.85:
				fmt.Print("██")

			case v > 0.55:
				fmt.Print("▓▓")

			case v > 0.25:
				fmt.Print("▒▒")

			default:
				fmt.Print("░░")
			}
		}

		fmt.Println(" │")
	}

	fmt.Println("└────────────────┘")
}

func printImagePrediction(
	img []float64,
	trueLabel string,
	predLabel string,
	ok bool,
) {
	status := "ОШИБКА"

	if ok {
		status = "КОРРЕКТНО"
	}

	printImage8x8(
		img,
		"Тестовое изображение",
	)

	fmt.Printf(
		"Ожидалось     : %s\n",
		trueLabel,
	)

	fmt.Printf(
		"Предсказание  : %s\n",
		predLabel,
	)

	fmt.Printf(
		"Статус        : %s\n",
		status,
	)
}

func maxProb(v []float64) float64 {
	best := 0.0

	for _, x := range v {

		if x > best {
			best = x
		}
	}

	return best
}

func argmaxRows(t *tensor.Tensor) []float64 {
	rows := t.Shape[0]
	cols := t.Shape[1]

	out := make([]float64, rows)

	for i := 0; i < rows; i++ {

		base := i * t.Strides[0]

		best := 0
		bestVal := t.Data[base]

		for j := 1; j < cols; j++ {

			if t.Data[base+j] > bestVal {

				bestVal = t.Data[base+j]
				best = j
			}
		}

		out[i] = float64(best)
	}

	return out
}

func oneHotToFloat(t *tensor.Tensor) []float64 {
	rows := t.Shape[0]
	cols := t.Shape[1]

	out := make([]float64, rows)

	for i := 0; i < rows; i++ {

		base := i * t.Strides[0]

		for j := 0; j < cols; j++ {

			if t.Data[base+j] == 1 {

				out[i] = float64(j)
				break
			}
		}
	}

	return out
}
