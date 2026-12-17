# Черновики измерений

Скрипты, которыми 17.12.2026 получены числа в [ADR 0001](../docs/adr/0001-neyroset-na-tensorflow.md). Это не код продукта: они написаны наспех, без проверок и тестов. Продукт пишется заново по [техническому заданию](../docs/specs/06-tehnicheskoe-zadanie.md).

Данных, векторов и обученных весов в репозитории нет, их нужно получить заново.

## Подготовка

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python tensorflow==2.22.0 tensorflow-text==2.22.0 scikit-learn pandas pyarrow ctranslate2 sentencepiece
```

Каталог данных `D` создаётся отдельно от скриптов:

| Путь в `D` | Откуда |
| --- | --- |
| `use/model/` | распаковать `https://tfhub.dev/google/universal-sentence-encoder-multilingual/3?tf-hub-format=compressed` |
| `ruarg/train.tsv` | `https://raw.githubusercontent.com/dialogue-evaluation/RuArg/main/data/train.tsv` |
| `xnli/{train,validation}.parquet` | `https://huggingface.co/datasets/facebook/xnli/resolve/main/ru/{train,validation}-00000-of-00001.parquet` |
| `argq/{train,dev,test}.csv` | `https://huggingface.co/datasets/ibm-research/argument_quality_ranking_30k/resolve/main/{train,dev,test}.csv` |
| `persuade/train.bin` | `https://drive.usercontent.google.com/download?id=13phHyDzIsb0MHyJr6q-B-qIa9P2tM135&export=download&confirm=t` |
| `ddo/debates.json` | из архива `https://ndownloader.figshare.com/files/52066586`, MD5 `74e3aa50f7c12a769eb75f42a8970bb9`; `users.json` не извлекать |
| `iq2/iq2-corpus/` | распаковать `http://zissou.infosci.cornell.edu/convokit/datasets/iq2-corpus/iq2_corpus.zip` |
| `mt/` | `config.json`, `model.bin`, `shared_vocabulary.json`, `source.spm`, `target.spm` из `https://huggingface.co/ooeoeo/opus-mt-en-ru-ct2-float16/resolve/main/` |

## Порядок запуска

Запуск: `.venv/bin/python -I S/скрипт.py D S [аргументы]`, где `D` — каталог данных, `S` — каталог этих скриптов. Пути указывать полностью: ключ `-I` не даёт Python подхватить чужие модули из каталога с данными.

| Шаг | Скрипт | Результат |
| --- | --- | --- |
| 1 | `embed.py`, `persuade_stats.py`, `ddo_prepare.py` | Векторы RuArg, ArgQ и XNLI, таблица частей сочинений, очищенные дебаты DDO |
| 2 | `ddo_embed.py`, `iq2_embed.py`, `prep2.py`, `titles.py` | Векторы дебатов, сочинений, речи ведущих и заголовков |
| 3 | `translate_all.py` | Русский перевод 6 000 сочинений, заголовков и 8 000 доводов |
| 4 | `heads.py`, `ddo_len.py`, `ddo_train.py`, `ru_check.py` | Простые классификаторы, простые правила и сеть, которая сразу называет победителя |
| 5 | `iq2_eval.py D S D/ddo/side_rnn0.keras D/ddo/side_rnn1.keras` | Проверка этой сети на IQ2 |
| 6 | `topic_similarity.py` | Порог общего предмета спора |
| 7 | `rubric_net.py D S persuade`, `rubric_net.py D S joint` | Прогоны 1 и 2 |
| 8 | `rubric_net2.py D S persuade`, `rubric_net2.py D S joint` | Прогоны 3 и 4 |
| 9 | `rubric_net3.py D S persuade МОДЕЛЬ.keras` | Прогон 5 |
| 10 | `rubric_net4.py D S persuade МОДЕЛЬ.keras` | Прогон 6 |
| 11 | `lib_check.py D S МОДЕЛЬ.keras` | Оценки примера с библиотекой по предложениям |
| 12 | `spec_check.py D S` | Применимость ответа по словам-связкам и близость сторон в трёх сценариях |

`common.py` содержит деление на предложения и загрузку энкодера, `ru_templates.py` — русские шаблоны.
