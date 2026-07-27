# dl-yolo

Ultralytics-совместимая реализация архитектуры DL-YOLO и конвертер весов
обычного YOLO в DL-YOLO.

> "DL-YOLO: A Multi-Scale Feature Fusion Detection Algorithm for Low-Light
> Environments", *Computers, Materials & Continua* (CMC), 2026.
> https://www.techscience.com/cmc/v87n2/66579

Пакет не модифицирует установленный `ultralytics` на диске — вся интеграция
делается рантайм-регистрацией модулей (см. [Как это устроено](#как-это-устроено)).

## Установка

`dlyolo` не опубликован на PyPI — устанавливается из клонированного репозитория:

```bash
git clone <this-repo>
cd dl-yolo
pip install -e .   # подтянет torch и ultralytics==8.4.55 как зависимости
```

## Возможности

- **Конвертер весов** (`dlyolo.convert`) — берёт любой загружаемый через
  Ultralytics чекпоинт YOLO (`.pt`, любая версия/scale/число классов) и
  превращает его в чекпоинт DL-YOLO той же scale и числа классов: веса
  архитектурно неизменившихся слоёв переносятся как есть, новые слои
  инициализируются заново.
- **Архитектура DL-YOLO** (`dlyolo/cfg/dlyolo11.yaml` + `dlyolo/modules.py`)
  — модули `MSFConv` и `C3k2DWR` из статьи, реализованные как обычные
  Ultralytics `nn.Module`; можно строить и обучать с нуля, без конвертации.
- **Лосс WIoU-v3** (`dlyolo.DLYOLO`) — опциональная замена
  `ultralytics.YOLO`, обучающая с лоссом из статьи вместо штатного CIoU.
- Результат конвертации — обычный чекпоинт Ultralytics: грузится и
  обучается через `ultralytics.YOLO(...)`/`.train()` как любой другой `.pt`.

## Быстрый старт

Конвертация весов через CLI:

```bash
python -m dlyolo.convert path/to/yolo11s.pt path/to/dlyolo11s.pt
```

Дальше — обычное обучение через ultralytics:

```python
import dlyolo  # регистрирует модули DL-YOLO в ultralytics - обязательно перед загрузкой чекпоинта dlyolo
from ultralytics import YOLO

model = YOLO("path/to/dlyolo11s.pt")
model.train(data="coco8.yaml", epochs=100)          # стандартный цикл обучения ultralytics, лосс CIoU+DFL
```

## Рецепты

**Конвертация с явным указанием scale/числа классов** (по умолчанию берутся
из исходного чекпоинта):

```bash
python -m dlyolo.convert yolo11m.pt dlyolo11m_custom.pt --scale m --nc 5
```

или через Python API:

```python
import dlyolo
report = dlyolo.convert("yolo11m.pt", "dlyolo11m_custom.pt", scale="m", nc=5)
print(report["params_transferred_pct"])  # доля перенесённых параметров
```

**Конвертация из другого семейства YOLO** (например, YOLOv8) работает так же
— доля перенесённых весов будет ниже, так как совпадает меньше слоёв:

```bash
python -m dlyolo.convert yolov8n.pt dlyolo11n_from_v8.pt --scale n
```

**Обучение с лоссом WIoU-v3 из статьи** вместо штатного CIoU:

```python
import dlyolo
model = dlyolo.DLYOLO("path/to/dlyolo11s.pt")
model.train(data="coco8.yaml", epochs=100)          # тот же trainer, но box-лосс - WIoU-v3
```

**Архитектура DL-YOLO без конвертации** (случайная инициализация, обучение с нуля):

```python
import dlyolo
from ultralytics import YOLO
model = YOLO("dlyolo/cfg/dlyolo11.yaml")            # scale берётся из имени файла или задаётся отдельно
model.train(data="coco8.yaml", epochs=300)
```

**Использование кастомных модулей напрямую** (например, в своей архитектуре):

```python
from dlyolo.modules import MSFConv, C3k2DWR
```

## Структура репозитория

| Файл | Назначение |
|---|---|
| `dlyolo/modules.py` | `MSFConv`, `C3k2DWR` (+ `PConv`, `DWR`, `BottleneckDWR`, `C3kDWR`) - модули из статьи |
| `dlyolo/cfg/dlyolo11.yaml` | Архитектура DL-YOLO, производная от `ultralytics/cfg/models/11/yolo11.yaml` |
| `dlyolo/registry.py` | Рантайм-регистрация модулей выше в YAML-парсере Ultralytics (без правок на диске) |
| `dlyolo/convert.py` | Конвертер (`convert()` + CLI `python -m dlyolo.convert`) |
| `dlyolo/loss.py` | Лосс WIoU-v3 (`WIoULoss`, `BboxLossWIoU`, `WIoUDetectionLoss`) |
| `dlyolo/model.py` | `DLYOLO`/`DLYOLODetectionModel`/`DLYOLODetectionTrainer` - обучение с WIoU |

## Как это устроено

Статья строит DL-YOLO поверх YOLO11: `MSF-Conv` заменяет stride-2 `Conv` в
backbone, `C3k2-DWR` заменяет `C3k2` в neck. `dlyolo/cfg/dlyolo11.yaml`
повторяет это один в один поверх штатного `yolo11.yaml` — с теми же
индексами слоёв, теми же `SPPF`/`C2PSA`/`Detect`, только с заменой этих
конкретных блоков.

Ultralytics не даёт официального способа добавить свои модули в
YAML-парсер без правки самого пакета — `dlyolo/registry.py` решает это,
подменяя `ultralytics.nn.tasks.parse_model` в рантайме на копию, которая
дополнительно знает про `MSFConv`/`C3k2DWR`, но ведёт себя тождественно
штатной для всего остального (это проверено отдельно).

Конвертер (`dlyolo/convert.py`) строит модель DL-YOLO нужного scale/nc и
переносит из исходного чекпоинта каждый тензор, совпавший по
`(имя параметра, форма)` — тот же механизм, что `BaseModel.load()`
использует в самом Ultralytics для transfer learning. Совпавшие по
архитектуре слои (backbone `C3k2`, `SPPF`, `C2PSA`, `Detect` и т. д.)
переносятся один в один; новые/изменившиеся слои (`MSFConv`, внутренности
`C3k2DWR`) инициализируются заново.

Подробности по допущениям, сделанным там, где статья не публикует точных
гиперпараметров, и по результатам проверки корректности — в отдельных
(незакоммиченных) заметках разработки, не входящих в этот README.
