# Go-NN-Learn

AI/Deep Learning framework in Go.

## Showcase

# 1. Классификация текста (support routing)

go test ./tests/showcase -run TestTextClassification -v -count=1

# 2. Антиспам классификация сообщений

go test ./tests/showcase -run TestMessageClassification -v -count=1

# 3. Прогнозирование данных (sales forecasting)

go test ./tests/showcase -run TestForecasting -v -count=1

# 4. Классификация изображений (computer vision)

go test ./tests/showcase -run TestImageClassification -v -count=1

# 5. Классификация реальных изображений

go test ./tests/showcase -run TestRealImageClassification -v
