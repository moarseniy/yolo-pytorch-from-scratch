# YOLOv3 с нуля на PyTorch

Небольшая самостоятельная реализация YOLOv3 только на PyTorch. В неё входят
основа Darknet-53, top-down пирамида масштабов для объединения признаков с
шагами 32, 16 и 8, три детекционные головы, назначение якорей целям, функция
потерь, декодирование предсказаний и подавление немаксимумов по классам.

## Установка

Проект рассчитан на Python 3.12. Единственная зависимость во время работы — PyTorch.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Пакет также можно установить в режиме разработки командой `python -m pip install -e .`.

## Структура проекта

- `yolov3/backbone.py` — извлекатель признаков Darknet-53.
- `yolov3/layers.py` — свёрточные, остаточные и детекционные блоки.
- `yolov3/model.py` — сеть YOLOv3, top-down пирамида масштабов и декодирование предсказаний.
- `yolov3/loss.py` — сопоставление якорей и функция потерь.
- `yolov3/postprocess.py` — NMS на чистом PyTorch.
- `yolov3/anchors.py` — стандартные якоря YOLOv3.

```python
import torch

from yolov3 import YOLOv3, YOLOv3Loss, non_max_suppression

num_classes = 80
model = YOLOv3(num_classes)
criterion = YOLOv3Loss(num_classes)

images = torch.randn(2, 3, 416, 416)
raw_outputs = model(images)  # масштабы 8, 16 и 32; выходы — сырые логиты

# Цели дополнены до общей длины: нормализованные cx, cy, width, height, class_id.
# Строка с width=height=0 считается заполнителем.
targets = torch.zeros(2, 1, 5)
targets[0, 0] = torch.tensor([0.5, 0.5, 0.2, 0.3, 4])
loss = criterion(raw_outputs, targets)

decoded = model.decode(raw_outputs, image_size=(416, 416))
detections = non_max_suppression(decoded)
```

Модель принимает RGB-тензоры формы `(batch, 3, height, width)`. Для стандартных
размеров карт признаков высота и ширина должны делиться на 32. Функция потерь
ожидает квадратные изображения: стандартные якоря заданы в пикселях для такого
входа. Координаты целевых рамок нормализованы. Декодированные предсказания
используют ту же систему координат и могут выходить за границы изображения;
NMS ограничивает рамки диапазоном `[0, 1]` и возвращает строки
`(x1, y1, x2, y2, confidence, class_id)` с нормализованными координатами.

В реализации нет загрузчика данных и предобученных весов, а также цикла
обучения и настройки оптимизатора.
