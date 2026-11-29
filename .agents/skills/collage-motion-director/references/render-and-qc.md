# Рендер и проверка

Запускайте команды из корня Vox Director. Для воспроизводимого каталога воспользуйтесь подготовкой материалов и сценарием из репозитория.

```bash
python -m examples.collage_motion.build_photo_showreel out/photo-showreel
python -m collage_motion frame out/photo-showreel/showreel.json 51 out/photo-showreel/frame.png
python -m collage_motion render out/photo-showreel/showreel.json out/photo-showreel/showreel.mp4
python .agents/skills/collage-motion-director/scripts/check_render.py \
  out/photo-showreel/showreel.mp4 --scene out/photo-showreel/showreel.json \
  --min-seconds 36 --max-seconds 48 --silent \
  --contact out/photo-showreel/contact.jpg
```

Для готового проекта Vox Director добавьте `collage_scene` на кадр в `beats.json` и выполните `python -m collage_motion vox out/project`. Сборка звука и итогового выпуска использует привычный `scripts/assemble.py`.

## Критерии приёмки

1. Сверьте H.264, размер, FPS, длительность, количество кадров и дорожки с ТЗ. При расхождении исправьте сценарий или экспорт.
2. Просмотрите контактный лист всех сцен. У каждой анимации должны быть отчётливые начальная, промежуточная и финальная фазы. Проверьте подписи, безопасные поля, текстуру, границы шума и наложение слоёв.
3. Сгиб, рулон и переворот показывают перспективу и соответствующие оборот или кромку с меняющимся освещением. Разрыв оставляет две отдельные половины и открывает нижний материал. Параллакс виден при относительном изменении положения планов. Переход между композициями имеет два полноценных кадра.
4. У контура линия проходит заданный путь. Рисунок и фотография совпадают по регистрации. Растр в середине состоит из отдельных точек. Фрагменты сходятся без видимых щелей в финале.
5. Декодируйте весь экспорт. Проверьте отсутствие чёрного кадра, видеоошибок, дрожания текста и случайного выхода главного объекта из кадра. При необходимости просмотрите клип в реальном времени и сравните движения с постановкой.
6. Запишите кодек, длительность, разрешение, FPS, SHA-256 и итог тестов. Укажите известные ограничения и место хранения. Рендер и исходники публикуются только в согласованном объёме.

## Воспроизводимая проверка v2

```sh
python -m collage_motion effects --v2
python -m collage_motion frame .agents/skills/collage-motion-director/examples/v2-preset-scene.json 34 out/preset-v2.png
python -m collage_motion render .agents/skills/collage-motion-director/examples/v2-preset-scene.json out/preset-v2.mp4
python .agents/skills/collage-motion-director/scripts/check_render.py out/preset-v2.mp4 \
  --scene .agents/skills/collage-motion-director/examples/v2-preset-scene.json \
  --min-seconds 3.2 --max-seconds 3.2 --silent
```

Проверьте исходный и перекодированный кадры. При знакомстве с новым модулем снимите несколько проб с изменённым ключевым параметром и с прозрачными краями. Сравните одинаковый кадр при повторном рендере. Для `reverse` проверьте возврат геометрии и альфы, а для стоп-моушна проверяйте временной блок в целом. По готовому MP4 выполните полный decode, проверьте кадры на границах тактов, промежуточные стадии и пригодность файла для выдачи.
