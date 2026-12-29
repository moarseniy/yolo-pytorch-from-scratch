# YOLOv3 с нуля на PyTorch

Самостоятельная реализация YOLOv3 на PyTorch с набором данных COCO и циклом
обучения. Сеть, функция потерь и подавление немаксимумов реализованы без
`torchvision`; Pillow используется для чтения изображений и аугментаций.
Параметры модели, данных, обучения и предсказаний хранятся в YAML-файле.
Описание архитектуры и метода — в [статье YOLOv3](https://pjreddie.com/static/papers/YOLOv3.pdf).

## Установка

Проект рассчитан на Python 3.12. Зависимости: PyTorch, Pillow и PyYAML.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Пакет также можно установить в режиме разработки командой `python -m pip install -e .`.

## Структура проекта

- `yolov3/backbone.py` — извлекатель признаков Darknet-53.
- `yolov3/layers.py` — свёрточные, остаточные и детекционные блоки.
- `yolov3/model.py` — сеть YOLOv3, пирамида масштабов сверху вниз и декодирование предсказаний.
- `yolov3/loss.py` — сопоставление якорей и функция потерь.
- `yolov3/postprocess.py` — подавление немаксимумов на чистом PyTorch.
- `yolov3/config.py` — загрузка и проверка YAML-конфигурации.
- `yolov3/data.py` — загрузка COCO, вписывание изображений и аугментации.
- `train.py` — обучение с SGD и многомасштабным входом.
- `predict.py` — инференс на одном изображении и сохранение рамок.
- `configs/yolov3_coco.yaml` — параметры модели, COCO, обучения и вывода.

```python
import torch

from yolov3 import YOLOv3, YOLOv3Loss, non_max_suppression
from yolov3.config import load_config

config = load_config("configs/yolov3_coco.yaml")
num_classes = config["model"]["num_classes"]
anchors = config["model"]["anchors"]
model = YOLOv3(
    num_classes,
    anchors,
    config["model"]["batch_norm_epsilon"],
    config["model"]["batch_norm_momentum"],
    config["model"]["leaky_relu_slope"],
    config["model"]["max_log_wh"],
)
criterion = YOLOv3Loss(
    num_classes,
    anchors,
    config["loss"]["ignore_threshold"],
    config["model"]["max_log_wh"],
)

images = torch.randn(2, 3, 416, 416)
raw_outputs = model(images)  # масштабы 8, 16 и 32; выходы — сырые логиты

# Цель содержит нормализованные центр x/y, ширину, высоту и метки классов.
# Строка с нулевой шириной и высотой считается заполнителем.
targets = torch.zeros(2, 1, 4 + num_classes)
targets[0, 0, :4] = torch.tensor([0.5, 0.5, 0.2, 0.3])
targets[0, 0, 4 + 4] = 1  # класс с индексом 4
loss = criterion(raw_outputs, targets)

decoded = model.decode(raw_outputs, image_size=(416, 416))
detections = non_max_suppression(
    decoded,
    config["inference"]["confidence_threshold"],
    config["inference"]["iou_threshold"],
    config["inference"]["max_detections"],
)
```

Модель принимает RGB-тензоры формы `(batch, 3, height, width)`. Для стандартных
размеров карт признаков высота и ширина должны делиться на 32. Функция потерь
ожидает квадратные изображения: стандартные якоря заданы в пикселях для такого
входа. Координаты целевых рамок нормализованы. Декодированные предсказания
используют ту же систему координат и могут выходить за границы изображения.
Подавление немаксимумов ограничивает рамки диапазоном `[0, 1]` и возвращает строки
`(x1, y1, x2, y2, уверенность, номер_класса)` с нормализованными координатами.

## Обучение на COCO

Автоматической загрузки COCO в проекте нет. Сначала скачай архивы изображений
train2017 и аннотаций вручную с [официальной страницы набора COCO](https://cocodataset.org/#download),
распакуй их и положи файлы в такую структуру:

```text
data/coco/
├── train2017/
└── annotations/
    └── instances_train2017.json
```

Все параметры модели, функции потерь, данных, обучения, аугментаций и
постобработки заданы в `configs/yolov3_coco.yaml`: параметры SGD, импульс,
затухание весов, расписание скорости обучения, размеры микропакета и
многомасштабный диапазон.

```bash
python train.py --config configs/yolov3_coco.yaml
```

Инференс использует checkpoint из `output.checkpoint` в YAML. Пути входного
изображения и результата задаются явно:

```bash
python predict.py --config configs/yolov3_coco.yaml \
  --image path/to/image.jpg \
  --output results/image.jpg
```

Чтобы изменить длительность или другие параметры, измени YAML-конфигурацию.
Обучение настроено на 500200 шагов, как в `yolov3.cfg` Darknet. Аугментации включают
случайную обрезку, горизонтальное отражение и изменения оттенка, насыщенности
и яркости. Разметка каждой рамки хранится как нормализованные `cx, cy, w, h`
и вектор классов длины `num_classes`; несколько элементов вектора могут быть
равны единице.

Регрессия рамки использует сумму квадратов ошибок по координатам центра и
размерам, взвешенную множителем `(2 - w * h)`. Уверенность объекта и классы
обучаются бинарной кросс-энтропией.
