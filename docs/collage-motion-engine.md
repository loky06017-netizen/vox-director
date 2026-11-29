# Collage Motion Engine

Локальный движок Vox Director для программной анимации бумажных коллажей. Python задаёт монтаж, положение и геометрию слоёв. Pillow и NumPy вычисляют кадры. FFmpeg собирает H.264 MP4. Исходные изображения, сценарий и готовые кадры остаются на машине, где запущен рендер.

## Запуск

Из корня Vox Director. Для демонстрации с кириллицей нужен доступный в системе шрифт DejaVu Sans.

```bash
python -m pip install -e .
python -m examples.collage_motion.build_photo_showreel out/photo-showreel
python -m collage_motion render out/photo-showreel/showreel.json out/photo-showreel/collage-motion-showreel-photographic.mp4
```

```bash
python -m collage_motion effects
python -m collage_motion frame out/photo-showreel/showreel.json 51 out/photo-showreel/frame.png
python -m unittest discover -s tests -v
```

В актуальном каталоге **Lunar Field Notes** 12 демонстраций на фотографиях NASA и процедурной бумаге. Хронометраж 42 секунды. Размер 1080 × 1920, 30 FPS, H.264 MP4 без звуковой дорожки. Первый демонстрационный сценарий по-прежнему можно собрать скриптом `examples/collage_motion/build_showreel.py`. [Отчёт о новой версии](collage-motion-engine-delivery.md)

## Сценарий

Один JSON задаёт частоту кадров, список сцен, кадрирование, ассеты и эффекты. Система координат идёт от верхнего левого угла. При `design_width: 540` слой с `width: 180` займёт 360 пикселей в кадре шириной 1080 при единичном зуме. Положение слоя задаётся по центру. Больший `z` рисуется поверх предыдущих слоёв. `depth` определяет отклик на движение камеры, а `screen_space` фиксирует плашку в кадре. Порядок массива `effects` задаёт порядок применения, интервалы могут перекрываться.

```json
{
  "version": 1,
  "size": [1080, 1920],
  "design_width": 540,
  "fps": 30,
  "seed": 41,
  "assets": {"paper": "textures/cutout.png"},
  "shots": [{
    "duration": 3.2,
    "color": "#f4e5cb",
    "camera": [{
      "effect": "camera_push_in",
      "duration": 3.2,
      "params": {"zoom": 0.18}
    }],
    "layers": [{
      "asset": "paper",
      "position": [270, 502],
      "width": 348,
      "depth": 0.65,
      "shadow": 0.23,
      "effects": [{
        "effect": "paper_unfold",
        "start": 0.28,
        "duration": 1.7,
        "speed": 1.0,
        "ease": "smoother",
        "reverse": false,
        "params": {"direction": "left", "panels": 4, "intensity": 76}
      }]
    }]
  }]
}
```

`start` и `duration` измеряются в секундах сцены. `speed` делит длительность. `ease` поддерживает `linear`, `smooth`, `smoother`, `in`, `out` и `spring`. `reverse` переворачивает прогресс эффекта. Для выборочного размытия движения можно задать в сцене `motion_samples: 2` и `shutter: 0.5`. Кадр включает среднее нескольких экспозиций внутри интервала затвора.

Для перехода между двумя композициями задайте `transition` в сцене. Внутри укажите тайминг эффекта `seamless_transition` и `to` с собственными `color`, `layers` и опциональными `camera`. Обе композиции вычисляются на времени текущей сцены. Пропишите подписи в массиве `overlays`, который отрисовывается после перехода и не принадлежит ни одной из композиций. [Рабочий JSON-пример](../.agents/skills/collage-motion-director/examples/composition-transition.json)

Сценарии можно проверять редактором с поддержкой [JSON Schema](../collage_motion/scene.schema.json). Вызывающая система может сформировать JSON из текста вне процесса рендера. Сам рендерер принимает структурированные данные.

## Эффекты

| Группа | Имена и основные параметры |
|---|---|
| Бумага | `paper_unfold` — `panels`, `intensity` в градусах. `paper_fold` — `hinge` от 0 до 1, `intensity` в градусах. `paper_roll` — `radius` как доля ширины. `paper_curl` — `hinge`, `intensity`, `settle`. `paper_tear` — `intensity`, `seed`, `fiber`. `page_turn` — `intensity` кривизны. `paper_crumple` — `grid`, `intensity`, `seed`. `paper_fragment_assembly` — `grid` [колонки, строки], `intensity`, `seed`, `stagger`. |
| Проявление | `stroke_reveal` — `path` в нормированных координатах, `width`, `color`. `hand_draw_reveal` — `paths`, `width`, `seed`. `sketch_to_photo` — `drawing` для зарегистрированного рисунка, `shape` или `seed` для выбора маски. `halftone_reveal` — `spacing`, `direction`. `ink_reveal` — `seed`, `softness`. `brush_reveal` — `strokes`, `direction`, `seed`. `erase_reveal` — `seed`. `mask_reveal` — `shape` (`ripped` или `iris`), `direction`, `center`, `feather`. |
| Вырезки | `cutout_drop` — `height`, `angle`, `shadow`. `cutout_flip` — `direction`, `perspective`, `protect_portrait`. `cutout_slide` — `offset` или `trajectory`, `elasticity`, `angle`. `collage_assembly` — `order`, `count`, `stagger`, `entrance`. `stop_motion` — `fps`, `intensity`, `seed`. `puppet_animation` — `parts` с `asset`, `pivot`, `angle`, `phase`, `cycles`, `offset`. `photo_morph` — `asset` и опциональные `from_points`, `to_points`, `triangles`. `cutout_shadow` — `height`, `travel`, `strength`. |
| Камера и монтаж | `multi_layer_parallax` — `offset`, `zoom`, `arc`. `camera_push_in` и `camera_pull_out` — `zoom`. `camera_pan` — `offset`. `camera_orbit` — `degrees`, `radius`. `rack_focus` — `depths`, `aperture`. `match_cut` — `asset`, `cut_at`, `register`. `seamless_transition` — `asset`, `feather`, `direction`. Первые шесть задаются в `camera`. `match_cut` применяется к слою, а `seamless_transition` поддерживает и слой, и полную композицию через `transition.to`. |

Для перспективных поверхностей доступны `direction` (вправо, влево, вверх, вниз через `right`, `left`, `up`, `down`), `perspective`, `back` и `shadow`. Оборот листа имеет собственный цвет, а освещение зависит от ориентации полос и граней. При сгибе, завитке и рулоне изображение проецируется на движущиеся панели. Смятие аппроксимируется сеткой. Сортировка граней по средней глубине рассчитана на короткие редакционные эффекты и может показывать пересечения на экстремальной геометрии. Дополнительный GPU-решатель столкновений для этих эффектов не используется.

Чтобы сохранить портрет, держите лицо на жёстком слое и настраивайте глубину и камеру в сцене. В кукольном режиме каждый PNG-слой регистрируется на одном холсте, а `pivot` задаётся долями его размера. `photo_morph` по умолчанию выполняет наложение зарегистрированных фото. Деформация по треугольникам включается явным `protect_portrait: false` и требует заданных контрольных точек. `match_cut` использует выбранный монтажный стык и заданную регистрацию объектов, поэтому источники стоит кадрировать под этот стык при подготовке сцены.

Новый эффект объявляется декоратором `register("name", target="layer")`. Функция получает `Pose` или `Camera`, прогресс 0–1, словарь параметров и `Context` с изображениями и seed. Модуль эффекта импортируется до вызова `load_scene`.

## Vox Director

Добавьте `collage_scene` в нужный объект кадра в обычном `beats.json`. Путь к сцене считается от папки проекта.

```json
{
  "id": "opening",
  "shots": [
    {"id": "paper", "collage_scene": "scenes/open.json"}
  ]
}
```

```bash
python -m collage_motion vox out/story --beat opening
python scripts/assemble.py out/story
```

Адаптер сохраняет MP4 в `clips/`, а после успешного рендера всех выбранных кадров записывает `clip_path` и фактическую `dur` в манифест. Остальные кадры и настройки сохраняются. Для `assemble.py` по-прежнему нужны звук и параметры обычного проекта Vox Director. Самостоятельная команда `render` сразу выдаёт готовое видео без звука. Настройки FPS выходной сборки определяет сам Vox Director.

[Сравнение движков и первичные источники](collage-motion-engine-research.md)
