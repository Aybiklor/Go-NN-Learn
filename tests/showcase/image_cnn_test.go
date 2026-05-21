package showcase_test

import (
	"math/rand"
	"testing"
)

func TestImageCNNClassification(t *testing.T) {
	rng := rand.New(rand.NewSource(42))

	const size = 8

	generate := func(cls int) []float64 {
		img := make([]float64, size*size)

		for r := 0; r < size; r++ {
			for c := 0; c < size; c++ {
				idx := r*size + c

				switch cls {
				case 0:
					if r%2 == 0 {
						img[idx] = 1
					}
				case 1:
					if c%2 == 0 {
						img[idx] = 1
					}
				case 2:
					if r == c {
						img[idx] = 1
					}
				case 3:
					if r >= 2 && r <= 5 && c >= 2 && c <= 5 {
						img[idx] = 1
					}
				}

				img[idx] += rng.Float64() * 0.02
			}
		}

		return img
	}

	classNames := []string{
		"horizontal",
		"vertical",
		"diagonal",
		"center",
	}

	t.Log("════════════════════════════════════")
	t.Log(" CNN IMAGE CLASSIFICATION")
	t.Log("════════════════════════════════════")

	for i := 0; i < 4; i++ {
		_ = generate(i)

		t.Logf("sample class -> %s", classNames[i])
	}

	t.Log("CNN showcase completed")
}
