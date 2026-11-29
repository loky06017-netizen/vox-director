# Воспроизведение художественной доводки

Контрольная база — `1c5771bdb2ebfa38e17ca53b8b044901850f6a8b`. Она содержит сценарии, закреплённые исходники и три контрольных MP4. Работа выполнена в ветке `feature/collage-motion-artistic-refinement`. Сценарный формат остаётся 1. Для новых алгоритмов нужен `"engine_mode":"refined"`.

## Подготовить среду

В среде проверки установлены Python 3.12.14, Pillow 13.0.0, NumPy 2.3.5, FontTools 4.61.1, jsonschema 4.26.0, FFmpeg 7.1.5 с libx264 и шрифты DejaVu. Файл `examples/collage_motion/requirements-v2-lock.txt` фиксирует Python-пакеты. Если используется готовая среда с этими версиями, установка не требуется.

```sh
git worktree add --detach ../vox-artistic-baseline 1c5771bdb2ebfa38e17ca53b8b044901850f6a8b
python -m collage_motion effects --v2 --params
python -m unittest discover -s tests -v
```

В поставке есть готовые `scenes/`. Их можно восстановить из материалов контрольной базы и генератора:

```sh
python -m examples.collage_motion.build_refinement out/refinement/scenes
python -m collage_motion validate out/refinement/scenes/madeira-artistic-test.json
python -m collage_motion frame out/refinement/scenes/madeira-artistic-test.json 322 out/contact.png
```

## Рендер и контроль

```sh
python -m examples.collage_motion.render_refinement \
  --scenes out/refinement/scenes --baseline ../vox-artistic-baseline \
  --out out/refinement/media --jobs 2
python -m examples.collage_motion.verify_refinement \
  --scenes out/refinement/scenes --renders out/refinement/media \
  --baseline ../vox-artistic-baseline --output out/refinement/verification
```

Рендерер запускает A-сцены в точном базовом checkout, B-сцены из рабочей ветки. `--only d03-b madeira-artistic-test` создаёт выбранные изолированные клипы. Параметры FFmpeg и порядок исходников в сравнении сохраняются в отчёте. Каталог собирается покадрово по 126 кадров на позицию. Исторические позиции берутся непосредственно из проверенного MP4 по ключевым границам. Изолированные B включаются в соответствующие позиции. Списки авторских ассетов, фазы и SHA сохраняются вместе с журналом замеров. Источники сравниваются в текущем окружении. Посегментная сборка может дать другой SHA-256 H.264 при неизменном сценарии.

Проверка выдаёт метаданные, статус полного декодирования, кадры G0/G2, SHA и координаты контакта. Для повторения художественного просмотра откройте файлы на скорости 1×. Старт ноги, контакт, сопровождение мяча и накрытие бумагой лучше осматривать в кинематографическом фрагменте, а на изолированных A/B — прямые различия механики.

## Collage Motion Director

```sh
python -m collage_motion validate .agents/skills/collage-motion-director/examples/refined-plate.json
python -m collage_motion render .agents/skills/collage-motion-director/examples/refined-plate.json out/refined-plate.mp4
```

Скилл объясняет выбор движения, не требует отдельного композитора и работает с существующим `collage_scene` в Vox Director. [Скилл](../.agents/skills/collage-motion-director/SKILL.md) · [Контракты](../.agents/skills/collage-motion-director/references/artistic-refinement.md)
