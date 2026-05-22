package showcase_test

import (
	"testing"

	api "github.com/Hirogava/Go-NN-Learn/pkg/api"
)

func TestTextClassification(t *testing.T) {
	printHeader("ТЕСТ 1 — КЛАССИФИКАЦИЯ ТЕКСТА (РОУТИНГ ОБРАЩЕНИЙ)")

	texts := []string{
		// billing
		"refund payment invoice charged twice",
		"subscription payment failed card",
		"cancel subscription billing problem",
		"incorrect charge on invoice",
		"payment declined purchase failed",
		"refund requested wrong payment",
		"money returned to card",
		"problem with transaction",

		// technical
		"application crash login error",
		"server timeout internal error",
		"database connection failed",
		"api request failed backend issue",
		"bug after latest deployment",
		"system unavailable cannot login",
		"critical production bug",
		"service unavailable internal error",

		// sales
		"request product demo pricing",
		"enterprise plan information",
		"discount for business account",
		"need consultation before purchase",
		"pricing details for company",
		"talk to sales representative",
		"need quote for product",
		"interested in premium plan",
	}

	labels := []string{
		"billing", "billing", "billing", "billing",
		"billing", "billing", "billing", "billing",

		"technical", "technical", "technical", "technical",
		"technical", "technical", "technical", "technical",

		"sales", "sales", "sales", "sales",
		"sales", "sales", "sales", "sales",
	}

	cfg := api.DefaultTrainConfig()
	cfg.Epochs = 80
	cfg.HiddenDim = 64
	cfg.LearningRate = 0.004
	cfg.Seed = 42

	var finalAcc float64

	clf := api.NewTextClassifier(
		cfg,
		func(e api.FitEvent) {
			finalAcc = e.Accuracy

			if (e.Epoch+1)%20 == 0 || e.Epoch == 0 {
				printProgress(
					e.Epoch+1,
					e.Epochs,
					e.Loss,
					e.Accuracy,
				)
			}
		},
	)

	printSuccess("Обучение модели...")

	err := clf.Fit(texts, labels)
	if err != nil {
		t.Fatalf("ошибка обучения: %v", err)
	}

	printSeparator()

	printSuccess(
		"Обучение завершено успешно ✔",
	)

	t.Logf(
		"\n━━━ Финальная accuracy: %.2f%%",
		finalAcc*100,
	)

	demo := []struct {
		text string
		want string
	}{
		{
			"payment charged twice refund please",
			"billing",
		},
		{
			"application crashed after update",
			"technical",
		},
		{
			"need enterprise pricing information",
			"sales",
		},
		{
			"api timeout service unavailable",
			"technical",
		},
		{
			"want to cancel subscription",
			"billing",
		},
		{
			"need consultation before purchase",
			"sales",
		},
	}

	printHeader("ЖИВЫЕ ПРЕДСКАЗАНИЯ МОДЕЛИ")

	correct := 0

	for _, d := range demo {
		pred, err := clf.Predict(
			[]string{d.text},
		)

		if err != nil {
			t.Fatalf(
				"ошибка predict: %v",
				err,
			)
		}

		proba, _ := clf.PredictProba(
			[]string{d.text},
		)

		conf := maxProb(
			proba[0],
		)

		ok := pred[0] == d.want
		if ok {
			correct++
		}

		printPrediction(
			d.text,
			pred[0],
			conf,
			ok,
		)
	}

	printSeparator()

	acc := float64(correct) /
		float64(len(demo))

	t.Logf(
		"\n━━━ Точность демонстрации: %.1f%% (%d/%d)",
		acc*100,
		correct,
		len(demo),
	)

	if correct < 5 {
		t.Fatal(
			"слишком мало правильных предсказаний",
		)
	}
}
