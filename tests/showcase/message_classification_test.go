package showcase_test

import (
	"strings"
	"testing"

	api "github.com/Hirogava/Go-NN-Learn/pkg/api"
)

func TestMessageClassification(t *testing.T) {
	printHeader("ТЕСТ 2 — КЛАССИФИКАЦИЯ СООБЩЕНИЙ (SPAM DETECTOR)")

	texts := []string{
		// spam
		"win free iphone click now",
		"claim money prize urgent",
		"free bonus casino win",
		"easy money online fast",
		"loan approved instant click",
		"winner reward claim now",
		"free gift limited offer",
		"urgent prize click here",
		"earn money quick online",
		"bonus reward no payment",

		// ham
		"team meeting tomorrow",
		"please review attached report",
		"deployment successful staging environment",
		"project update from manager",
		"call client at noon",
		"send final presentation",
		"sprint planning monday",
		"code review completed",
		"please update documentation",
		"meeting moved to friday",
	}

	labels := []string{
		"spam", "spam", "spam", "spam", "spam",
		"spam", "spam", "spam", "spam", "spam",

		"ham", "ham", "ham", "ham", "ham",
		"ham", "ham", "ham", "ham", "ham",
	}

	cfg := api.DefaultTrainConfig()
	cfg.Epochs = 60
	cfg.HiddenDim = 48
	cfg.LearningRate = 0.005
	cfg.Seed = 42

	var finalAcc float64

	clf := api.NewTextClassifier(
		cfg,
		func(e api.FitEvent) {
			finalAcc = e.Accuracy

			if (e.Epoch+1)%15 == 0 || e.Epoch == 0 {
				printProgress(
					e.Epoch+1,
					e.Epochs,
					e.Loss,
					e.Accuracy,
				)
			}
		},
	)

	printSuccess("Обучение антиспам-модели...")

	if err := clf.Fit(texts, labels); err != nil {
		t.Fatalf(
			"ошибка обучения: %v",
			err,
		)
	}

	printSeparator()

	t.Logf(
		"\n━━━ Финальная accuracy: %.2f%%",
		finalAcc*100,
	)

	inbox := []struct {
		message string
		want    string
	}{
		{
			"free money click now urgent",
			"spam",
		},
		{
			"team sync tomorrow at 10",
			"ham",
		},
		{
			"claim reward winner",
			"spam",
		},
		{
			"please review latest report",
			"ham",
		},
		{
			"limited offer free prize",
			"spam",
		},
		{
			"deployment completed successfully",
			"ham",
		},
	}

	printHeader("ВХОДЯЩИЕ СООБЩЕНИЯ")

	correct := 0

	for _, msg := range inbox {

		pred, err := clf.Predict(
			[]string{msg.message},
		)
		if err != nil {
			t.Fatalf(
				"ошибка predict: %v",
				err,
			)
		}

		proba, _ := clf.PredictProba(
			[]string{msg.message},
		)

		conf := maxProb(
			proba[0],
		)

		ok := pred[0] == msg.want
		if ok {
			correct++
		}

		icon := "✉"
		label := "ОБЫЧНОЕ"

		if pred[0] == "spam" {
			icon = "×"
			label = "SPAM"
		}

		status := "✘"
		if ok {
			status = "ꪜ"
		}

		t.Logf(
			"\n%s %s Сообщение:",
			status,
			icon,
		)

		t.Logf(
			"   %q",
			msg.message,
		)

		t.Logf(
			"   ├─ Класс        : %s",
			label,
		)

		t.Logf(
			"   ├─ Предсказание : %s",
			strings.ToUpper(pred[0]),
		)

		t.Logf(
			"   └─ Уверенность  : %s",
			confidenceBar(conf),
		)
	}

	printSeparator()

	acc := float64(correct) /
		float64(len(inbox))

	t.Logf(
		"\n━━━ Точность классификации: %.1f%% (%d/%d)",
		acc*100,
		correct,
		len(inbox),
	)

	if correct < 5 {
		t.Fatal(
			"модель классифицирует слишком плохо",
		)
	}
}
