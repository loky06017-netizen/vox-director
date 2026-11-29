# Collage Motion Engine · независимый аудит художественной доводки

Проверяемый коммит движка — `c4677ec8e464d8fbd81b76887cc35f6b1d713116`. Исходная ветка доводки — `feature/collage-motion-artistic-refinement`. Контрольная версия v2.0 закреплена коммитом `1c5771bdb2ebfa38e17ca53b8b044901850f6a8b`. Ветка `audit/collage-motion-artistic-refinement` добавляет материалы для передачи и их контрольные суммы.

## Демонстрации

| Ролик | Длительность | Кадры | Файл |
|---|---:|---:|---|
| Каталог 24 эффектов | 100,8 с | 3 024 | [MP4](videos/full-showreel-artistic-refinement.mp4) |
| 13 сравнений D01–D13 | 109,2 с | 3 276 | [MP4](videos/before-after-artistic-refinement.mp4) |
| Мадейра | 18 с | 540 | [MP4](videos/madeira-artistic-test.mp4) |
| Четыре пробы входов и выходов | 16,8 с | 504 | [MP4](videos/paper-entrances-and-exits.mp4) |

Ролики поставлены в исходных файлах. У них один поток H.264, 1080 × 1920, 30 FPS. В сравнении A и B показаны последовательно и в полном кадре. В [манифесте](scenes/manifest.json) указаны точные интервалы. [A/B по отдельности и тесты входов и выходов](clips/) · [13 исходных проб G0](verification/g0/baseline-clips/) · [Демонстрация скилла](verification/skill-example.mp4)

## Код и материалы проверки

- [Технический отчёт D01–D13](COLLAGE_MOTION_ENGINE_ARTISTIC_REFINEMENT_REPORT.md) · [Диагностика G0](docs/collage-motion-artistic-g0.md)
- [Движок](collage_motion/) · [Генератор и рендер](examples/collage_motion/) · [Тесты](tests/) · [Сценарии и ассеты](scenes/)
- [Collage Motion Director](.agents/skills/collage-motion-director/SKILL.md) · [Каталог эффектов](.agents/skills/collage-motion-director/references/effects.md) · [Пресеты](.agents/skills/collage-motion-director/presets/) · [ZIP скилла](collage-motion-director.zip)
- [Техническая проверка](verification/verification.json) · [Время рендера](verification/render-timing.json) · [Контакт и склейка](verification/contact-and-cut.json) · [Проверка перед передачей](verification/transfer/)
- [Команды воспроизведения](docs/collage-motion-artistic-run.md) · [Патч движка](artistic-refinement.patch) · [Права и атрибуция](AUDIT_MEDIA_RIGHTS.md)

В GitHub ZIP по SHA коммита лежит предусмотренный для передачи снимок дерева. Пакет включает предыдущую v2.0, поскольку от неё зависят контрольные пробы и воспроизводимость сравнения. После распаковки исполните команду из корня дерева.

```sh
sha256sum --check --strict AUDIT_SHA256SUMS
```

[Полный список файлов с размерами и SHA-256](AUDIT_FILE_LIST.tsv) · [Контрольные суммы для проверки](AUDIT_SHA256SUMS)

Для художественной приёмки G3 просмотрите сравнения и Мадейру при скорости 1×. Критерии по каждому D01–D13 указаны в техническом отчёте. Условный план с ногами отмечен в ролике и используется для проверки движения на вырезках.
