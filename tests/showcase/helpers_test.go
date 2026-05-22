package showcase_test

import (
	"fmt"
	"math"
	"strings"

	"github.com/Hirogava/Go-NN-Learn/pkg/tensor"
)

func printHeader(title string) {
	fmt.Println()

	width := 72
	line := strings.Repeat("═", width)

	fmt.Printf("╔%s╗\n", line)
	fmt.Printf("║ %-70s ║\n", title)
	fmt.Printf("╚%s╝\n", line)
}

func printSeparator() {
	fmt.Println("  " + strings.Repeat("─", 62))
}

func printSuccess(msg string) {
	fmt.Printf("  ✅ %s\n", msg)
}

func printWarning(msg string) {
	fmt.Printf("  ⚠️  %s\n", msg)
}

func buildBar(v float64, width int) string {
	if v < 0 {
		v = 0
	}
	if v > 1 {
		v = 1
	}

	fill := int(v * float64(width))

	return "[" +
		strings.Repeat("█", fill) +
		strings.Repeat("░", width-fill) +
		"]"
}

func confidenceBar(v float64) string {
	if v < 0 {
		v = 0
	}
	if v > 1 {
		v = 1
	}

	n := int(v * 20)

	return "[" +
		strings.Repeat("■", n) +
		strings.Repeat("·", 20-n) +
		fmt.Sprintf("] %.1f%%", v*100)
}

func printProgress(
	epoch int,
	total int,
	loss float64,
	acc float64,
) {
	fmt.Printf(
		"  эпоха %2d/%d | loss=%8.4f | accuracy=%6.2f%% %s\n",
		epoch,
		total,
		loss,
		acc*100,
		buildBar(acc, 36),
	)
}

func printPrediction(
	input string,
	pred string,
	conf float64,
	ok bool,
) {
	icon := "❌"
	if ok {
		icon = "✅"
	}

	fmt.Printf("\n  %s Вход:\n", icon)
	fmt.Printf("     %q\n", input)

	fmt.Printf("     ├─ Предсказание : %s\n",
		strings.ToUpper(pred))

	fmt.Printf("     └─ Уверенность  : %s\n",
		confidenceBar(conf))
}

func printForecast(
	x float64,
	expected float64,
	predicted float64,
) {
	diff := math.Abs(expected - predicted)

	icon := "✅"
	if diff > 8 {
		icon = "⚠️"
	}

	fmt.Printf(
		"  %s x=%6.1f | ожидалось=%8.2f | модель=%8.2f | Δ=%6.2f\n",
		icon,
		x,
		expected,
		predicted,
		diff,
	)
}

func printImage8x8(
	data []float64,
	title string,
) {
	fmt.Printf("\n  🖼 %s\n", title)
	fmt.Println("  ┌────────────────┐")

	for r := 0; r < 8; r++ {
		fmt.Print("  │ ")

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

	fmt.Println("  └────────────────┘")
}

func printImagePrediction(
	img []float64,
	trueLabel string,
	predLabel string,
	ok bool,
) {
	icon := "❌"
	if ok {
		icon = "✅"
	}

	printImage8x8(
		img,
		"Тестовое изображение",
	)

	fmt.Printf(
		"  %s Правда: %-24s | Модель: %s\n",
		icon,
		trueLabel,
		predLabel,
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
