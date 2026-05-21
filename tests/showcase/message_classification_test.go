package showcase_test

import (
	"fmt"
	"strings"
	"testing"

	api "github.com/Hirogava/Go-NN-Learn/pkg/api"
)

func TestMessageClassification(t *testing.T) {
	trainTexts := []string{
		"win free iphone now",
		"claim your money prize",
		"cheap pills buy now",
		"limited time offer",
		"earn money from home",
		"click here to win",

		"i need help with account",
		"please reset password",
		"my order is missing",
		"application keeps crashing",
		"cannot login to system",
		"payment was declined",

		"hello how are you",
		"good morning",
		"hi nice to meet you",
		"welcome aboard",
		"good evening",
		"hey what is up",
	}

	trainLabels := []string{
		"spam", "spam", "spam", "spam", "spam", "spam",
		"support", "support", "support", "support", "support", "support",
		"greeting", "greeting", "greeting", "greeting", "greeting", "greeting",
	}

	testTexts := []string{
		"win money now",
		"please help me login",
		"hello good morning",
		"cheap discount pills",
		"my account does not work",
		"hi how are you",
	}

	testLabels := []string{
		"spam",
		"support",
		"greeting",
		"spam",
		"support",
		"greeting",
	}

	cfg := api.DefaultTrainConfig()
	cfg.Epochs = 40
	cfg.BatchSize = 4
	cfg.HiddenDim = 64
	cfg.LearningRate = 0.003
	cfg.Seed = 42

	var logs strings.Builder

	clf := api.NewTextClassifier(cfg, func(e api.FitEvent) {
		if (e.Epoch+1)%10 == 0 || e.Epoch == 0 {
			fmt.Fprintf(&logs,
				"epoch %02d/%d | loss=%.4f | acc=%.2f\n",
				e.Epoch+1,
				e.Epochs,
				e.Loss,
				e.Accuracy,
			)
		}
	})

	t.Log("════════════════════════════════════")
	t.Log(" MESSAGE CLASSIFICATION SHOWCASE")
	t.Log(" spam | support | greeting")
	t.Log("════════════════════════════════════")

	if err := clf.Fit(trainTexts, trainLabels); err != nil {
		t.Fatal(err)
	}

	t.Log(logs.String())

	preds, err := clf.Predict(testTexts)
	if err != nil {
		t.Fatal(err)
	}

	probas, err := clf.PredictProba(testTexts)
	if err != nil {
		t.Fatal(err)
	}

	correct := 0

	for i := range testTexts {
		maxProb := 0.0
		for _, p := range probas[i] {
			if p > maxProb {
				maxProb = p
			}
		}

		mark := "✗"
		if preds[i] == testLabels[i] {
			mark = "✓"
			correct++
		}

		t.Logf("%s %-30s -> %-10s (%.1f%%)",
			mark,
			testTexts[i],
			preds[i],
			maxProb*100,
		)
	}

	acc := float64(correct) / float64(len(testTexts))

	t.Logf("FINAL ACCURACY: %.2f%%", acc*100)

	if acc < 0.75 {
		t.Fatalf("accuracy too low: %.2f", acc)
	}
}
