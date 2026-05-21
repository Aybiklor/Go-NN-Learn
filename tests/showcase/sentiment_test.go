package showcase

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

// =====================================================
// SIMPLE SENTIMENT SHOWCASE
// =====================================================

type Sample struct {
	Text  string
	Label int
}

var labels = []string{
	"positive",
	"negative",
	"neutral",
}

func TestTextSentimentClassification(t *testing.T) {

	train := []Sample{
		// positive
		{"amazing product", 0},
		{"excellent quality", 0},
		{"very good service", 0},
		{"fantastic experience", 0},
		{"i love this", 0},
		{"perfect result", 0},
		{"really happy", 0},
		{"great support", 0},

		// negative
		{"absolutely terrible", 1},
		{"very bad", 1},
		{"worst purchase", 1},
		{"awful experience", 1},
		{"i hate this", 1},
		{"poor quality", 1},
		{"extremely disappointing", 1},
		{"broken product", 1},

		// neutral
		{"works okay", 2},
		{"average experience", 2},
		{"nothing special", 2},
		{"acceptable quality", 2},
		{"normal product", 2},
		{"decent enough", 2},
		{"okay overall", 2},
		{"it is fine", 2},
	}

	// =====================================================
	// BUILD VOCABULARY
	// =====================================================

	vocab := map[string]int{}
	idx := 0

	for _, s := range train {
		words := strings.Fields(strings.ToLower(s.Text))
		for _, w := range words {
			if _, ok := vocab[w]; !ok {
				vocab[w] = idx
				idx++
			}
		}
	}

	inputSize := len(vocab)
	outputSize := 3

	// =====================================================
	// SIMPLE LINEAR MODEL
	// =====================================================

	weights := make([][]float64, inputSize)
	for i := range weights {
		weights[i] = make([]float64, outputSize)
	}

	bias := make([]float64, outputSize)

	lr := 0.01
	epochs := 120

	// =====================================================
	// TRAINING
	// =====================================================

	for epoch := 0; epoch < epochs; epoch++ {

		correct := 0
		loss := 0.0

		for _, sample := range train {

			x := vectorize(sample.Text, vocab)

			logits := forward(x, weights, bias)
			probs := softmax(logits)

			pred := argmax(probs)
			if pred == sample.Label {
				correct++
			}

			loss += -math.Log(probs[sample.Label] + 1e-9)

			// gradient step
			for j := 0; j < outputSize; j++ {

				grad := probs[j]
				if j == sample.Label {
					grad -= 1
				}

				for i := 0; i < inputSize; i++ {
					weights[i][j] -= lr * grad * x[i]
				}

				bias[j] -= lr * grad
			}
		}

		if epoch == 0 || (epoch+1)%20 == 0 {
			acc := float64(correct) / float64(len(train))
			avgLoss := loss / float64(len(train))

			t.Logf(
				"epoch %03d/%03d | loss=%.4f | acc=%.2f",
				epoch+1,
				epochs,
				avgLoss,
				acc,
			)
		}
	}

	// =====================================================
	// TEST SAMPLES
	// =====================================================

	tests := []Sample{
		{"amazing quality", 0},
		{"absolutely terrible", 1},
		{"works okay", 2},
		{"nothing special", 2},
		{"very good", 0},
		{"poor experience", 1},
	}

	correct := 0

	for _, tc := range tests {

		x := vectorize(tc.Text, vocab)
		logits := forward(x, weights, bias)
		probs := softmax(logits)

		pred := argmax(probs)
		confidence := probs[pred] * 100

		ok := pred == tc.Label
		if ok {
			correct++
		}

		status := "✗"
		if ok {
			status = "✓"
		}

		t.Logf(
			"%s %-24s -> %-10s (%.1f%%)",
			status,
			tc.Text,
			labels[pred],
			confidence,
		)
	}

	accuracy := float64(correct) / float64(len(tests))

	t.Log("════════════════════════════════════")
	t.Logf(" SENTIMENT ACCURACY = %.2f%%", accuracy*100)
	t.Log("════════════════════════════════════")

	if accuracy < 0.80 {
		t.Fatal("accuracy too low")
	}
}

// =====================================================
// HELPERS
// =====================================================

func vectorize(text string, vocab map[string]int) []float64 {

	x := make([]float64, len(vocab))

	words := strings.Fields(strings.ToLower(text))

	for _, w := range words {
		if idx, ok := vocab[w]; ok {
			x[idx] += 1
		}
	}

	return x
}

func forward(x []float64, weights [][]float64, bias []float64) []float64 {

	out := make([]float64, len(bias))

	for j := range out {

		out[j] = bias[j]

		for i := range x {
			out[j] += x[i] * weights[i][j]
		}
	}

	return out
}

func softmax(x []float64) []float64 {

	maxVal := x[0]
	for _, v := range x {
		if v > maxVal {
			maxVal = v
		}
	}

	exps := make([]float64, len(x))
	sum := 0.0

	for i, v := range x {
		e := math.Exp(v - maxVal)
		exps[i] = e
		sum += e
	}

	for i := range exps {
		exps[i] /= sum
	}

	return exps
}

func argmax(x []float64) int {

	idx := 0
	best := x[0]

	for i, v := range x {
		if v > best {
			best = v
			idx = i
		}
	}

	return idx
}

func Example() {
	fmt.Println("Go-NN-Learn sentiment showcase")
}
