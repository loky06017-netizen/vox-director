# Запуск Collage Motion Engine v2.0

Рабочий комплект рассчитан на Python 3.10+, FFmpeg и ffprobe с `libx264`, а также установленный шрифт DejaVu Sans. В Cloud Codex использованы Python 3.12.14 и FFmpeg 7.1.5. Под Linux установите FFmpeg и шрифт через пакетный менеджер ОС. Для точной проверки версий Python-пакетов можно применить `examples/collage_motion/requirements-v2-lock.txt` с Python 3.12.

## Запуск из ветки GitHub

В клоне этой ветки сценарии, используемые ассеты и MP4 находятся в `artifacts/collage-motion-v2/`. Установите зависимости и проверьте файлы и локальный движок из корня репозитория:

```sh
git clone --branch feature/collage-motion-engine-v2 https://github.com/loky06017-netizen/vox-director.git
cd vox-director
python -m venv .venv
. .venv/bin/activate
python -m pip install . jsonschema
(cd artifacts/collage-motion-v2 && sha256sum -c SHA256SUMS)
python -m unittest discover -s tests -v
python -m collage_motion frame artifacts/collage-motion-v2/scenes/cinematic-test.json 340 out/madeira-preview.png
```

Чтобы повторить сравнение, создайте отдельную рабочую копию v1 командой `git worktree add --detach ../vox-director-v1 9511fbc7dd41e45dfdbcad804cfe722423a862e2`. Для команд рендеринга ниже замените `../scenes` на `artifacts/collage-motion-v2/scenes`.

## Распаковка комплекта

В ZIP находятся `source.git.bundle`, готовые `scenes/` с растровыми и векторными слоями, три `videos/`, журнал `verification/`, скилл и контрольные суммы. Распакуйте ZIP в отдельный каталог и из него выполните:

```sh
sha256sum -c SHA256SUMS
git clone -b feature/collage-motion-engine-v2 source.git.bundle vox-director-v2
git -C vox-director-v2 worktree add --detach ../vox-director-v1 9511fbc7dd41e45dfdbcad804cfe722423a862e2
cd vox-director-v2
python -m venv .venv
. .venv/bin/activate
python -m pip install .
python -m pip install jsonschema
python -m collage_motion effects --v2
python -m unittest discover -s tests -v
```

При установке с доступом к пакетам можно использовать заранее скачанные колёса. Сам рендер загружает изображения, шрифты и кодировщик локально. Для H.264 требуется `libx264`, проверка доступности — `ffmpeg -hide_banner -encoders`.

## Повторить комплект

```sh
python -m collage_motion frame ../scenes/cinematic-test.json 340 out/madeira-preview.png
python -m examples.collage_motion.render_v2 \
  --scenes ../scenes --output out/acceptance --baseline ../vox-director-v1
python -m examples.collage_motion.verify_v2 \
  --scenes ../scenes --renders out/acceptance --output out/verification \
  --baseline ../vox-director-v1 --decode
```

`render_v2.py` сохраняет промежуточные MP4 отдельных шотов в `parts/` и замеры в `render-timing.json`. `--suites full`, `compare` или `cine` ограничивает запуск одним роликом. `--preview` снимает шесть фаз каждого шота. Для одного короткого сценария подойдёт `python -m collage_motion render scene.json movie.mp4`.

Чтобы пересобрать сценарии из необрезанных источников, используйте `python -m examples.collage_motion.build_v2 out/scenes --madeira-layers path/to/registered-layers`. В указанной папке нужны зарегистрированные RGBA-слои размером 941 × 1672. Заранее собранные `scenes/` из ZIP уже содержат обрезанные материалы и координаты. Для своего фото подготовьте прозрачный фон, архитектурные и передние планы, полную голову и перекрывающиеся части тела. Пользовательские контуры экспортируйте в SVG с `viewBox`.

## Использовать с Vox Director

В `beats.json` укажите `collage_scene` в описании нужного шота. Команда `python -m collage_motion vox path/to/project --beat BEAT_ID` отрендерит эти шоты, заполнит `clip_path` и уточнит `dur`. Готовые клипы можно также назначить через `clip_path` вручную и использовать в локальной сборке. [Скилл Collage Motion Director](../.agents/skills/collage-motion-director/SKILL.md)

## Повторить пресет

```sh
python -m collage_motion render \
  .agents/skills/collage-motion-director/examples/v2-preset-scene.json out/preset.mp4
python .agents/skills/collage-motion-director/scripts/check_render.py out/preset.mp4 \
  --scene .agents/skills/collage-motion-director/examples/v2-preset-scene.json \
  --min-seconds 3.2 --max-seconds 3.2 --silent
```

Перед выпуском проверьте совпадение длительности и числа кадров, удержание и форму деталей, порядок движения и читаемость подписи на декодированном видео.
